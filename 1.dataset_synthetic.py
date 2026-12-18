import os
import cv2 
import matplotlib.pyplot as plt
import albumentations as A
import numpy as np 

if __name__ == "__main__":
    verbose = True
    data_type = 'test'
    shift_type = 'rain'
    data_path = os.path.join(os.getcwd(), 'test')
    
    source_data_path= os.path.join(data_path,'images')
    save_path = os.path.join(data_path, 'images_shift_rain')
    data_ls = os.listdir(source_data_path)
    rain = A.RandomRain(p=1.0, rain_type= 'heavy')
    fog = A.RandomFog(p=1.0, fog_coef_range=(0.2, 0.4), alpha_coef=0.20)
    blur = A.MotionBlur(blur_limit=(51, 51), p=1.0)
    to_gray = A.ToGray(p=1.0)
    shadow = A.RandomShadow(shadow_roi=(0.0, 0.0, 1.0, 1.0),shadow_intensity_range=(0.45, 0.60),p=1.0)
    # domain_change_ls  = ['dimmed']
    for idx, img_name in enumerate(data_ls): 
        # shift_type = random.choices(domain_change_ls, weights=[50, 30, 20], k=1)[0]
        img = cv2.imread(os.path.join(source_data_path, img_name))
        height, width = img.shape[:2]
        y, x = np.ogrid[:height, :width]
        if shift_type == 'dimmed':
            synthetic_img = cv2.convertScaleAbs(img, alpha=0.25 , beta=0)
        if shift_type == 'rain':
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            synthetic_img = cv2.convertScaleAbs(img_rgb, alpha=0.6 , beta=0)
            synthetic_img = rain(image=synthetic_img)['image']
            synthetic_img = cv2.cvtColor(synthetic_img, cv2.COLOR_RGB2BGR)
        if shift_type == 'fog':
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            synthetic_img = fog(image=img_rgb)['image']
            synthetic_img = cv2.cvtColor(synthetic_img, cv2.COLOR_RGB2BGR)
        if shift_type == 'blur':
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            synthetic_img = blur(image=img_rgb)['image']
            synthetic_img = cv2.cvtColor(synthetic_img, cv2.COLOR_RGB2BGR)
        if shift_type == 'overexposed':
            synthetic_img = cv2.convertScaleAbs(img, alpha=1.85, beta=45)
        elif shift_type == 'glare':
            rng = np.random.default_rng()
            center_x = rng.integers(width)
            center_y = rng.integers(height)
            spread_x = rng.uniform(0.02, 0.20) * width
            spread_y = rng.uniform(0.03, 0.15) * height
            distance = ((x - center_x) / spread_x) ** 2 + ((y - center_y) / spread_y) ** 2
            glare = (0.85 * np.exp(-0.5 * distance))[..., None]
            synthetic_img = (img * (1 - glare) + 255 * glare).astype(np.uint8)
        elif shift_type == 'both': 
            dimmed_img = cv2.convertScaleAbs(img, alpha=0.25 , beta=0)
            rng = np.random.default_rng()
            center_x = rng.integers(width)
            center_y = rng.integers(height)
            spread_x = rng.uniform(0.02, 0.20) * width
            spread_y = rng.uniform(0.03, 0.15) * height
            distance = ((x - center_x) / spread_x) ** 2 + ((y - center_y) / spread_y) ** 2
            glare = (0.85 * np.exp(-0.5 * distance))[..., None]
            synthetic_img = (dimmed_img * (1 - glare) + 255 * glare).astype(np.uint8)
        if verbose and idx < 10: 
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[0].set_title("Original")
            axes[0].axis("off")
            axes[1].imshow(cv2.cvtColor(synthetic_img, cv2.COLOR_BGR2RGB))
            axes[1].set_title(shift_type)
            axes[1].axis("off")
            plt.tight_layout()
            plt.show()
        cv2.imwrite(os.path.join(save_path, img_name), synthetic_img)

