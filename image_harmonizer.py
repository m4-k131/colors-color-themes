import os 
import argparse
import json

import numpy as np
import cv2
from typing import List

class Constants:
    DEFAULT_SCALING_FUNCTION = 'ease_in_out'
    DEFAULT_FACTOR = 0.6


class ScalingFunctions:
    SCALING_FUNCTIONS = {
        'linear': lambda f: f,
        'quadratic': lambda f: f**2,
        'cubic': lambda f: f**3,
        'ease_in_out': lambda f: 3*f**2 - 2*f**3
    }


def harmonize_colors(image:np.ndarray, palette:List[int], factor:float=0.6, scaling:str='ease_in_out') -> np.ndarray:
    """
    Shifts image colors towards a palette using CIELAB color space for perceptual uniformity.

    Args:
        image (np.ndarray): The input image in BGR format (as loaded by cv2).
        palette (list): A list of RGB color lists (e.g., [[R,G,B], ...]).
        factor (float): The maximum shift factor (0.0 to 1.0).
        scaling (str): The scaling function to apply to the factor. 
                       Options: 'linear', 'quadratic', 'cubic', 'ease_in_out'.

    Returns:
        np.ndarray: The color-harmonized image in BGR format.
    """
    if scaling not in ScalingFunctions.SCALING_FUNCTIONS:
        raise ValueError(f"Unknown scaling function: {scaling}. Available: {list(ScalingFunctions.SCALING_FUNCTIONS.keys())}")

    full_palette_rgb = palette + [[0, 0, 0], [255, 255, 255]]
    #Reshaping for easier vectorization
    palette_rgb_np = np.array(full_palette_rgb, dtype=np.uint8).reshape(1, -1, 3)
    palette_lab = cv2.cvtColor(palette_rgb_np, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    img_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    h, w, c = img_lab.shape
    pixels = img_lab.reshape(-1, 3).astype(np.float32)
    diff = pixels[:, np.newaxis, :] - palette_lab[np.newaxis, :, :]
    dist_sq = np.sum(diff**2, axis=2)
    nearest_indices = np.argmin(dist_sq, axis=1)
    nearest_colors = palette_lab[nearest_indices]
    shift_vector = nearest_colors - pixels
    scale_func = ScalingFunctions.SCALING_FUNCTIONS[scaling]
    modified_factor = scale_func(factor)
    #New value
    new_pixels = pixels + modified_factor * shift_vector
    new_img_lab = new_pixels.reshape(h, w, c)
    new_img_lab = np.clip(new_img_lab, 0, 255)
    new_img_lab_uint8 = new_img_lab.astype('uint8')
    new_img_bgr = cv2.cvtColor(new_img_lab_uint8, cv2.COLOR_LAB2BGR)
    return new_img_bgr

def main(image_path:str, theme:str, factor:float = Constants.DEFAULT_FACTOR, scaling_function:str = Constants.DEFAULT_SCALING_FUNCTION, out_path=None) -> None:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Could not find image file '{image_path}'")
    image = cv2.imread(image_path)
    paths_to_check = (os.path.join("themes_rgb", f"{theme}.json"), theme)
    theme_solved = next((p for p in paths_to_check if os.path.isfile(p)), None)
    if not theme_solved:
        raise FileNotFoundError(f"Could not find theme file for '{theme}'")
    with open(theme_solved, mode="r", encoding="utf-8") as f:
        theme_loaded = json.load(f)
    harmonized_image = harmonize_colors(image=image, palette=theme_loaded, factor=factor, scaling=scaling_function)
    out_path = out_path if out_path else os.path.join("outs", os.path.basename(image_path))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--theme", type=str, required=True)
    #optional
    parser.add_argument("--scaling_function", type=str, default=Constants.DEFAULT_FACTOR, required=False)
    parser.add_argument("--factor", type=float, default=Constants.DEFAULT_SCALING_FUNCTION, required=False)
    parser.add_argument("out_path", type=str, required=False)

    args = parser.parse_args()
    main(args.image_path, args.theme, args.scaling_function, args.factor, args.scaling_function, args.out_path)