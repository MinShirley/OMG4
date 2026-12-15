"""Convert an ENeRF-Outdoor sequence into the layout read by the ENeRF loader.

Input (official ENeRF-Outdoor release):
    <src>/images/<cam>/<frame:06d>.jpg
    <src>/optimized/intri.yml, extri.yml   (OpenCV calibration with distortion)

Output:
    <dst>/undistorted/c{cam:03d}_f{frame:06d}.png      undistorted frames
    <dst>/dense_manual/cameras.txt, images.txt         COLMAP text model (one shared PINHOLE camera)
    <dst>/colmap_{start}/dense/points3d.ply            initial point cloud
    <dst>/optimized/intri.yml, extri.yml               copy of the calibration (used by OMG4-FTGS)

Every view is undistorted to the same pinhole camera given by --fx/--fy/--cx/--cy
(defaults: the camera used to train the released ENeRF-Outdoor checkpoints).

Usage:
    python script/enerf2undistorted.py --src data/enerf_outdoor_raw/actor1_4 \
        --dst data/enerf_outdoor/actor1_4 --start 0 --num_frames 300
"""
import argparse
import os
import shutil
from multiprocessing import Pool

import cv2
import numpy as np
from plyfile import PlyData, PlyElement


def read_calib(src):
    fi = cv2.FileStorage(os.path.join(src, "optimized", "intri.yml"), cv2.FILE_STORAGE_READ)
    fe = cv2.FileStorage(os.path.join(src, "optimized", "extri.yml"), cv2.FILE_STORAGE_READ)
    node = fi.getNode("names")
    names = [node.at(i).string() for i in range(node.size())]
    calib = {}
    for name in names:
        calib[name] = dict(
            K=fi.getNode(f"K_{name}").mat(),
            D=fi.getNode(f"D_{name}").mat().ravel(),
            R=fe.getNode(f"Rot_{name}").mat(),
            T=fe.getNode(f"T_{name}").mat().ravel(),
        )
    return sorted(names), calib


def rotmat2qvec(R):
    # COLMAP convention (w, x, y, z)
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def undistort_view(job):
    src_dir, dst_dir, cam_idx, K, D, K_new, size, frames = job
    map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K_new, size, cv2.CV_32FC1)
    for f in frames:
        out = os.path.join(dst_dir, f"c{cam_idx:03d}_f{f:06d}.png")
        if os.path.exists(out):
            continue
        img = cv2.imread(os.path.join(src_dir, f"{f:06d}.jpg"))
        if img is None:
            raise FileNotFoundError(os.path.join(src_dir, f"{f:06d}.jpg"))
        cv2.imwrite(out, cv2.remap(img, map1, map2, cv2.INTER_LINEAR))
    return cam_idx


def write_random_ply(path, centers, num_pts=1000, seed=0):
    """Initial point cloud: uniform points in a box in front of the camera rig.
    OMG4 starts from a pretrained 4DGS checkpoint, so this only initialises the scene."""
    rng = np.random.default_rng(seed)
    lo, hi = centers.min(0) - 2.0, centers.max(0) + 2.0
    xyz = rng.uniform(lo, hi, size=(num_pts, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, size=(num_pts, 3)).astype(np.uint8)
    el = np.empty(num_pts, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    el["x"], el["y"], el["z"] = xyz.T
    el["red"], el["green"], el["blue"] = rgb.T
    PlyData([PlyElement.describe(el, "vertex")]).write(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="raw ENeRF-Outdoor sequence (images/, optimized/)")
    parser.add_argument("--dst", required=True)
    parser.add_argument("--start", type=int, default=0, help="first frame index")
    parser.add_argument("--num_frames", type=int, default=300)
    parser.add_argument("--fx", type=float, default=2168.06)
    parser.add_argument("--fy", type=float, default=2156.122)
    parser.add_argument("--cx", type=float, default=971.904)
    parser.add_argument("--cy", type=float, default=532.655)
    parser.add_argument("--ply", type=str, default="", help="optional initial point cloud to copy instead of a random one")
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()

    names, calib = read_calib(args.src)
    first = cv2.imread(os.path.join(args.src, "images", names[0], f"{args.start:06d}.jpg"))
    h, w = first.shape[:2]

    K_undist = np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]])

    def new_K(K):
        return K_undist

    undist_dir = os.path.join(args.dst, "undistorted")
    model_dir = os.path.join(args.dst, "dense_manual")
    ply_dir = os.path.join(args.dst, f"colmap_{args.start}", "dense")
    calib_dir = os.path.join(args.dst, "optimized")
    for d in (undist_dir, model_dir, ply_dir, calib_dir):
        os.makedirs(d, exist_ok=True)
    for name in ("intri.yml", "extri.yml"):
        shutil.copyfile(os.path.join(args.src, "optimized", name), os.path.join(calib_dir, name))

    with open(os.path.join(model_dir, "cameras.txt"), "w") as f:
        for i, name in enumerate(names):
            K = new_K(calib[name]["K"])
            f.write(f"{i + 1} PINHOLE {w} {h} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n")
    centers = []
    with open(os.path.join(model_dir, "images.txt"), "w") as f:
        for i, name in enumerate(names):
            c = calib[name]
            q = rotmat2qvec(c["R"])
            t = c["T"]
            centers.append(-c["R"].T @ t)
            f.write(f"{i + 1} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {i + 1} cam{int(name):02d}.png\n\n")

    ply_path = os.path.join(ply_dir, "points3d.ply")
    if args.ply:
        PlyData.read(args.ply).write(ply_path)
    else:
        write_random_ply(ply_path, np.stack(centers))

    frames = list(range(args.start, args.start + args.num_frames))
    jobs = [(os.path.join(args.src, "images", name), undist_dir, int(name), calib[name]["K"], calib[name]["D"],
             new_K(calib[name]["K"]), (w, h), frames) for name in names]
    with Pool(args.workers) as pool:
        for cam in pool.imap_unordered(undistort_view, jobs):
            print(f"view {cam:02d} done")
    print(f"[INFO] wrote {len(names)} views x {len(frames)} frames to {args.dst}")


if __name__ == "__main__":
    main()
