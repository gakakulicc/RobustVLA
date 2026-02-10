import jax
import jax.numpy as jnp
from jax import random, lax, vmap
import jax.scipy.ndimage as jndi
import jax.scipy.signal as signal

def uniform_range(key, minval, maxval, shape=()):
    """Generate uniform random numbers within a range"""
    return minval + (maxval - minval) * random.uniform(key, shape=shape)

def randint_range(key, minval, maxval, shape=()):
    """Generate integer random numbers within a range"""
    return random.randint(key, shape, minval, maxval)

def rgb_to_hsv(rgb):
    """Convert RGB color to HSV color space"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    
    max_val = jnp.max(rgb, axis=-1)
    min_val = jnp.min(rgb, axis=-1)
    delta = max_val - min_val
    
    h = jnp.zeros_like(max_val)
    delta_safe = jnp.where(delta < 1e-8, 1.0, delta)
    cond_r = (max_val == r) & (delta > 1e-8)
    cond_g = (max_val == g) & (delta > 1e-8)
    cond_b = (max_val == b) & (delta > 1e-8)
    
    h = jnp.where(
        cond_r, 
        (g - b) / delta_safe % 6,
        h
    )
    
    h = jnp.where(
        cond_g,
        2.0 + (b - r) / delta_safe,
        h
    )
    
    h = jnp.where(
        cond_b,
        4.0 + (r - g) / delta_safe,
        h
    )
    
    h = (h * 60) % 360
    s = jnp.where(max_val > 1e-8, delta_safe / max_val, 0.0)
    v = max_val
    
    return jnp.stack([h, s, v], axis=-1)

def hsv_to_rgb(hsv):
    """Convert HSV color to RGB color space"""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    
    h = h % 360
    c = v * s
    x = c * (1 - jnp.abs((h / 60) % 2 - 1))
    m = v - c
    cond0 = h < 60
    cond60 = (h >= 60) & (h < 120)
    cond120 = (h >= 120) & (h < 180)
    cond180 = (h >= 180) & (h < 240)
    cond240 = (h >= 240) & (h < 300)
    cond300 = h >= 300
    
    r = jnp.zeros_like(h)
    g = jnp.zeros_like(h)
    b = jnp.zeros_like(h)
    
    r = jnp.where(cond0 | cond300, c, r)
    r = jnp.where(cond60 | cond180, x, r)
    r = jnp.where(cond120 | cond240, 0, r)
    
    g = jnp.where(cond0 | cond180, x, g)
    g = jnp.where(cond60 | cond120, c, g)
    g = jnp.where(cond240 | cond300, 0, g)
    
    b = jnp.where(cond0 | cond120, 0, b)
    b = jnp.where(cond60 | cond240, x, b)
    b = jnp.where(cond180 | cond300, c, b)
    
    r += m
    g += m
    b += m
    
    return jnp.clip(jnp.stack([r, g, b], axis=-1), 0, 1)

def color_jittering(image, key):
    """Randomly adjust image brightness, contrast, saturation and hue"""
    key1, key2, key3, key4 = random.split(key, 4)
    
    brightness_factor = uniform_range(key1, 0.8, 1.2, shape=())
    image = image * brightness_factor
    
    contrast_factor = uniform_range(key2, 0.5, 1.5, shape=())
    mean = jnp.mean(image, axis=tuple(range(image.ndim - 3)), keepdims=True)
    image = contrast_factor * (image - mean) + mean
    
    hsv_img = rgb_to_hsv(image)
    
    saturation_factor = uniform_range(key3, 0.7, 1.3, shape=())
    hsv_img = hsv_img.at[..., 1].set(jnp.clip(hsv_img[..., 1] * saturation_factor, 0, 1))
    
    hue_factor = uniform_range(key4, -0.1, 0.1, shape=())
    hsv_img = hsv_img.at[..., 0].set(hsv_img[..., 0] + hue_factor * 180)
    return jnp.clip(hsv_to_rgb(hsv_img), 0, 1)

def light_intensity_adjustment(image, key):
    """Randomly adjust light intensity"""
    factor = uniform_range(key, 0.5, 2.0, shape=())
    return jnp.clip(image * factor, 0, 1)

def simulate_light_direction(image, key):
    """Simulate light direction - compatible with *b h w c format"""
    height, width = image.shape[-3], image.shape[-2]
    y_indices, x_indices = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing='ij')
    
    key1, key2 = random.split(key)
    center_x = uniform_range(key1, width//4, width*3//4, shape=())
    center_y = uniform_range(key2, height//4, height*3//4, shape=())

    distances = jnp.sqrt((x_indices - center_x)**2 + (y_indices - center_y)**2)

    max_dist = jnp.max(distances)
    light_mask = 1.0 - jnp.clip(distances / max_dist, 0, 1)

    light_mask = light_mask[..., jnp.newaxis]
    light_mask = light_mask[jnp.newaxis, ...]

    return jnp.clip(image * light_mask, 0, 1)

def add_shadow(image, key):

    height, width = image.shape[-3], image.shape[-2]
    
    key1, key2, key3, key4, key5 = random.split(key, 5)

    shadow_x = uniform_range(key1, 0, width//2, shape=())
    shadow_y = uniform_range(key2, 0, height//2, shape=())
    shadow_width = uniform_range(key3, width//4, width//2, shape=())
    shadow_height = uniform_range(key4, height//4, height//2, shape=())

    shadow_intensity = uniform_range(key5, 0.3, 0.7, shape=())

    y_indices, x_indices = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing='ij')
    in_shadow = (x_indices >= shadow_x) & (x_indices < shadow_x + shadow_width) & \
                (y_indices >= shadow_y) & (y_indices < shadow_y + shadow_height)

    shadow_mask = jnp.where(in_shadow, shadow_intensity, 1.0)
    shadow_mask = shadow_mask[..., jnp.newaxis]
    shadow_mask = shadow_mask[jnp.newaxis, ...]
    
    return jnp.clip(image * shadow_mask, 0, 1)

def image_shift(image, key):

    height, width = image.shape[-3], image.shape[-2]
    
    key1, key2 = random.split(key)
    max_shift_ratio = 0.1
    max_shift_x = int(width * max_shift_ratio)
    max_shift_y = int(height * max_shift_ratio)
    
    shift_x = randint_range(key1, -max_shift_x, max_shift_x + 1, shape=())
    shift_y = randint_range(key2, -max_shift_y, max_shift_y + 1, shape=())

    shifted_image = jnp.roll(image, shift_x, axis=-2)
    shifted_image = jnp.roll(shifted_image, shift_y, axis=-3)

    if shift_x > 0:
        shifted_image = shifted_image.at[..., :shift_x, :].set(0)
    elif shift_x < 0:
        shifted_image = shifted_image.at[..., shift_x:, :].set(0)
    
    if shift_y > 0:
        shifted_image = shifted_image.at[..., :shift_y, :, :].set(0)
    elif shift_y < 0:
        shifted_image = shifted_image.at[..., shift_y:, :, :].set(0)
    
    return jnp.clip(shifted_image, 0, 1)

def image_rotation(image, key):

    height, width = image.shape[-3], image.shape[-2]

    max_angle = 30.0
    angle = uniform_range(key, -max_angle, max_angle, shape=())

    angle_rad = jnp.deg2rad(angle)

    center_x = width / 2.0
    center_y = height / 2.0

    y_indices, x_indices = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing='ij')

    x_centered = x_indices - center_x
    y_centered = y_indices - center_y

    cos_angle = jnp.cos(angle_rad)
    sin_angle = jnp.sin(angle_rad)
    
    x_rotated = x_centered * cos_angle - y_centered * sin_angle + center_x
    y_rotated = x_centered * sin_angle + y_centered * cos_angle + center_y

    x_rotated = jnp.round(x_rotated).astype(jnp.int32)
    y_rotated = jnp.round(y_rotated).astype(jnp.int32)

    valid_mask = (x_rotated >= 0) & (x_rotated < width) & (y_rotated >= 0) & (y_rotated < height)

    rotated_image = jnp.zeros_like(image)

    x_safe = jnp.clip(x_rotated, 0, width - 1)
    y_safe = jnp.clip(y_rotated, 0, height - 1)

    sampled_values = image[..., y_safe, x_safe, :]

    valid_mask_expanded = valid_mask[..., jnp.newaxis]
    rotated_image = jnp.where(valid_mask_expanded, sampled_values, rotated_image)
    
    return jnp.clip(rotated_image, 0, 1)

def random_occlusion(image, key):
    height, width = image.shape[-3], image.shape[-2]
    
    key1, key2, key3, key4, key5 = random.split(key, 5)
    occlusion_width = uniform_range(key1, width//10, width//4, shape=())
    occlusion_height = uniform_range(key2, height//10, height//4, shape=())
    x = uniform_range(key3, 0, width - occlusion_width, shape=())
    y = uniform_range(key4, 0, height - occlusion_height, shape=())
    occlusion_color = random.uniform(key5, (3,), minval=0.0, maxval=1.0)
    y_indices, x_indices = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing='ij')
    occluded = (x_indices >= x) & (x_indices < x + occlusion_width) & \
               (y_indices >= y) & (y_indices < y + occlusion_height)

    occluded = occluded[..., jnp.newaxis]
    occluded = occluded[jnp.newaxis, ...]
    occlusion_color = jnp.broadcast_to(
        occlusion_color, 
        (1, 1, 1, 3)
    )
    
    return jnp.where(occluded, occlusion_color, image)

def object_based_occlusion(image, key):
    height, width = image.shape[-3], image.shape[-2]
    
    key1, key2, key3, key4, key5 = random.split(key, 5)
    object_x = uniform_range(key1, width//4, width*3//4, shape=())
    object_y = uniform_range(key2, height//4, height*3//4, shape=())
    object_width = uniform_range(key3, width//8, width//4, shape=())
    object_height = uniform_range(key4, height//8, height//4, shape=())
    occlusion_color = random.uniform(key5, (3,), minval=0.0, maxval=1.0)
    y_indices, x_indices = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing='ij')
    occluded = (x_indices >= object_x) & (x_indices < object_x + object_width) & \
               (y_indices >= object_y) & (y_indices < object_y + object_height)

    occluded = occluded[..., jnp.newaxis]
    occluded = occluded[jnp.newaxis, ...]

    occlusion_color = jnp.broadcast_to(
        occlusion_color, 
        (1, 1, 1, 3)
    )
    
    return jnp.where(occluded, occlusion_color, image)

def add_noise(image, key):
    shape = image.shape
    
    key1, key2, key3, key4 = random.split(key, 4)

    sigma = uniform_range(key1, 0.01, 0.1, shape=())
    gaussian_noise = sigma * random.normal(key2, shape)
    image = image + gaussian_noise
    
    salt_prob = uniform_range(key3, 0.001, 0.01, shape=())
    pepper_prob = uniform_range(key4, 0.001, 0.01, shape=())

    salt_mask_shape = shape[:-1]
    salt_mask = random.bernoulli(key3, salt_prob, salt_mask_shape)

    pepper_mask = random.bernoulli(key4, pepper_prob, salt_mask_shape)

    salt_mask = salt_mask[..., jnp.newaxis] if len(salt_mask_shape) < len(shape) else salt_mask
    image = jnp.where(salt_mask, 1.0, image)

    pepper_mask = pepper_mask[..., jnp.newaxis] if len(pepper_mask_shape) < len(shape) else pepper_mask
    image = jnp.where(pepper_mask, 0.0, image)
    
    return jnp.clip(image, 0, 1)

def create_gaussian_kernel(size, sigma):

    x = jnp.arange(size) - size // 2
    kernel_1d = jnp.exp(-0.5 * (x / sigma) ** 2)
    kernel_1d = kernel_1d / jnp.sum(kernel_1d)
    kernel_2d = jnp.outer(kernel_1d, kernel_1d)
    return kernel_2d

def gaussian_blur_signal(image, sigma):
    """Gaussian blur using jax.scipy.signal"""
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    kernel = create_gaussian_kernel(kernel_size, sigma)
    
    def process_single_image(single_image):
        def convolve_channel(channel):
            return signal.convolve2d(channel, kernel, mode='same')
        
        channels = [convolve_channel(single_image[..., i]) for i in range(single_image.shape[-1])]
        return jnp.stack(channels, axis=-1)
    
    return vmap(process_single_image)(image)

def simulate_blur(image, key):
    """Simulate Gaussian and motion blur - compatible with *b h w c format"""
    key1, key2 = random.split(key)
    blur_type = random.randint(key1, (), 0, 2)
    
    def gaussian_blur(args):
        image, key = args
        sigma_choice = random.randint(key, (), 0, 3)
        
        def apply_sigma(sigma_val):
            return gaussian_blur_signal(image, sigma_val)
        
        return lax.switch(
            sigma_choice,
            [
                lambda: apply_sigma(1.0),
                lambda: apply_sigma(5.0/3),
                lambda: apply_sigma(7.0/3)
            ]
        )
    
    def motion_blur(args):
        image, key = args
        angle = uniform_range(key, 0, 180, shape=())
        kernel_size = 7
        kernel = jnp.zeros((kernel_size, kernel_size))
        center = kernel_size // 2
        kernel = kernel.at[center, :].set(1.0 / kernel_size)
        
        # Simplified horizontal motion blur
        kernel = jnp.zeros((kernel_size, kernel_size))
        kernel = kernel.at[center, :].set(1.0 / kernel_size)
        
        def process_single_image(single_image):
            def convolve_channel(i):
                channel_2d = single_image[..., i]
                return signal.convolve2d(channel_2d, kernel, mode='same')
            
            channels = vmap(convolve_channel)(jnp.arange(single_image.shape[-1]))
            return jnp.transpose(channels, (1, 2, 0))
        
        return vmap(process_single_image)(image)
    
    return lax.cond(
        blur_type == 0,
        gaussian_blur,
        motion_blur,
        (image, key2)
    )

def add_scratch_and_stain(image, key):
    """Add scratches and stains - compatible with *b h w c format"""
    height, width = image.shape[-3], image.shape[-2]
    key1, key2 = random.split(key)
    
    def add_single_scratch(image, key):
        keyx, keyy, keyw, keya = random.split(key, 4)
        
        x = uniform_range(keyx, 0, width, shape=())
        y = uniform_range(keyy, 0, height, shape=())
        angle = uniform_range(keyw, 0, 180, shape=())
        length = uniform_range(keya, 20, 100, shape=())
        
        scratch_color = random.uniform(keya, (3,), minval=0.0, maxval=1.0)
        
        y_indices, x_indices = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing='ij')
        dx = jnp.cos(jnp.deg2rad(angle)) * length
        dy = jnp.sin(jnp.deg2rad(angle)) * length
        
        vx = x_indices - x
        vy = y_indices - y
        cross = jnp.abs(dx * vy - dy * vx)
        length_line = jnp.sqrt(dx**2 + dy**2)
        distance = cross / (length_line + 1e-8)
        
        scratch_width = 2.0
        scratched = distance < scratch_width
        
        scratched = scratched[..., jnp.newaxis]
        scratched = scratched[jnp.newaxis, ...]
        
        scratch_color = jnp.broadcast_to(
            scratch_color, 
            (1, 1, 1, 3)
        )
        
        return jnp.where(scratched, scratch_color, image)
    
    def add_single_stain(image, key):
        keyx, keyy, keyr, keyc = random.split(key, 4)
        
        x = uniform_range(keyx, 0, width, shape=())
        y = uniform_range(keyy, 0, height, shape=())
        radius = uniform_range(keyr, 5, 20, shape=())
        
        stain_color = random.uniform(keyc, (3,), minval=0.0, maxval=1.0)
        
        y_indices, x_indices = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing='ij')
        distance = jnp.sqrt((x_indices - x)**2 + (y_indices - y)**2)
        stained = distance < radius
        
        stained = stained[..., jnp.newaxis]
        stained = stained[jnp.newaxis, ...]
        
        stain_color = jnp.broadcast_to(
            stain_color, 
            (1, 1, 1, 3)
        )
        
        return jnp.where(stained, stain_color, image)
    
    image = add_single_scratch(image, key1)
    image = add_single_stain(image, key2)
    
    return jnp.clip(image, 0, 1)

def apply_random_augmentation(image, key, augmentation_type=None):
    """Apply random image augmentation - fully compatible with *b h w c format
    
    Args:
        image: Input image with shape (*b, h, w, c)
        key: JAX random key
        augmentation_type: Optional, specify augmentation type to apply
    
    Returns:
        Augmented image
    """
    if augmentation_type is None:
        key1, key2 = random.split(key)
        augmentation_idx = random.randint(key1, (), 0, 7)
        
        return lax.switch(
            augmentation_idx,
            [
                # color_jittering,
                light_intensity_adjustment,  
                simulate_light_direction,
                add_shadow,
                # random_occlusion,
                # object_based_occlusion,
                simulate_blur,
                add_scratch_and_stain,
                image_shift,
                image_rotation
            ],
            image,
            key2
        )
    else:
        if augmentation_type == 'color_jittering':
            return color_jittering(image, key)
        elif augmentation_type == 'light_intensity_adjustment':
            return light_intensity_adjustment(image, key)
        elif augmentation_type == 'simulate_light_direction':
            return simulate_light_direction(image, key)
        elif augmentation_type == 'add_shadow':
            return add_shadow(image, key)
        elif augmentation_type == 'random_occlusion':
            return random_occlusion(image, key)
        elif augmentation_type == 'object_based_occlusion':
            return object_based_occlusion(image, key)
        elif augmentation_type == 'simulate_blur':
            return simulate_blur(image, key)
        elif augmentation_type == 'add_scratch_and_stain':
            return add_scratch_and_stain(image, key)
        elif augmentation_type == 'image_shift':
            return image_shift(image, key)
        elif augmentation_type == 'image_rotation':
            return image_rotation(image, key)
        else:
            return image