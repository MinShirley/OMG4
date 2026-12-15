from torchvision.io import ImageReadMode, read_image
from torchvision.transforms import Resize
import os
from torchvision.io import ImageReadMode, decode_image
import json

class Camera:
    def __init__(self, image_path, H, W, timestamp, downsample=2
                 ):
 
        img = decode_image(image_path, mode=ImageReadMode.RGB)
        transform = Resize((int(H / downsample), int(W / downsample)))
        image = transform(img) / 255
       
        self.image_path = image_path
        self.image_name = os.path.basename(image_path)
        self.image = image
        self.timestamp = timestamp
        self.height = H/downsample
        self.width = W/downsample
 
 
def load_test_dataset(path, EXT="png"):
    with open(os.path.join(path, "transforms_test.json")) as json_file:
        contents = json.load(json_file)
    test_dataset = []
    H = contents['h']
    W = contents['w']
    for frame in contents['frames']:
        image_path = f"{path}/{frame['file_path']}.{EXT}"
        test_dataset.append(Camera(
            image_path = image_path, H=H, W=W, timestamp=frame['time']
        ))
    return test_dataset

def load_enerf_test_dataset(path, start_frame=0, num_frames=300, test_cam=8, fps=60.0):
    """ENeRF-Outdoor test view, read from the output of script/enerf2undistorted.py."""
    test_dataset = []
    for frame in range(start_frame, start_frame + num_frames):
        image_path = os.path.join(path, "undistorted", f"c{test_cam:03d}_f{frame:06d}.png")
        img = decode_image(image_path, mode=ImageReadMode.RGB)
        _, H, W = img.shape
        test_dataset.append(Camera(image_path=image_path, H=H, W=W, timestamp=frame / fps, downsample=1))
    return test_dataset
