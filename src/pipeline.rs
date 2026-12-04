extern crate image;
use image::{DynamicImage, GrayImage, Luma};

pub mod operations;
use operations::{prepare_leaf_mask};

const OTSU_BLOCK_SIZE: u32 = 600;

fn grayscale(image: &DynamicImage) -> GrayImage {
    let rgb_image = image.to_rgb8();

    GrayImage::from_fn(rgb_image.width(), rgb_image.height(), |x, y| {
        let [red, green, blue] = rgb_image.get_pixel(x, y).0;
        let gray = 0.299 * f64::from(red) + 0.587 * f64::from(green) + 0.114 * f64::from(blue);

        Luma([gray.round() as u8])
    })
}

fn otsu_threshold(img: &GrayImage, x_start: u32, y_start: u32, x_end: u32, y_end: u32) -> u8 {
    let total_pixels = ((x_end - x_start) * (y_end - y_start)) as f64;
    let mut histogram = [0u64; 256];
    for y in y_start..y_end {
        for x in x_start..x_end {
            histogram[img.get_pixel(x, y)[0] as usize] += 1;
        }
    }

    let mut pi = [0.0f64; 256];
    let mut ut = 0.0f64;
    for i in 0..256 {
        pi[i] = histogram[i] as f64 / total_pixels;
        ut += i as f64 * pi[i];
    }

    let mut w_k = 0.0f64; // Soma acumulada das probabilidades (w)
    let mut u_k = 0.0f64; // Soma acumulada do produto nível * probabilidade (u)
    let mut max_variance = -1.0f64;
    let mut limiar = 0u8;

    for k in 0..256 {
        w_k += pi[k];
        u_k += k as f64 * pi[k];

        let w_background = w_k;
        let w_foreground = 1.0 - w_k;

        if w_background > 0.0 && w_foreground > 0.0 {
            let numerator = ut * w_background - u_k;
            let variance = (numerator * numerator) / (w_background * w_foreground);

            if variance > max_variance {
                max_variance = variance;
                limiar = k as u8;
            }
        }
    }

    limiar
}

fn otsu(img: &mut GrayImage) {
    let (width, height) = img.dimensions();

    for y_start in (0..height).step_by(OTSU_BLOCK_SIZE as usize) {
        let y_end = y_start.saturating_add(OTSU_BLOCK_SIZE).min(height);
        for x_start in (0..width).step_by(OTSU_BLOCK_SIZE as usize) {
            let x_end = x_start.saturating_add(OTSU_BLOCK_SIZE).min(width);
            let limiar = otsu_threshold(img, x_start, y_start, x_end, y_end);

            for y in y_start..y_end {
                for x in x_start..x_end {
                    let pixel = img.get_pixel_mut(x, y);
                    pixel[0] = if pixel[0] > limiar { 0 } else { 255 };
                }
            }
        }
    }
}





fn border_mask(a: &mut GrayImage, b: &mut GrayImage, w: u32, h: u32) {
    let mut a_padded = GrayImage::from_pixel(w + 2, h + 2, Luma([0]));

    // Insercao da imagem a dentro do fundo de padding
    for y in 1..(h + 1) {
        for x in 1..(w + 1) {
            a_padded.put_pixel(x, y, image::Luma([a.get_pixel(x - 1, y - 1).0[0]]));
        }
    }

    let mut eroded_a = GrayImage::from_pixel(w + 2, h + 2, Luma([0]));

    //Erosao com elemento B em cruz
    for y in 1..(h + 1) {
        for x in 1..(w + 1) {
            //Elemento B simulado por comparacao de coordenadas
            if a_padded.get_pixel(x, y).0[0] == 255
                && a_padded.get_pixel(x - 1, y).0[0] == 255
                && a_padded.get_pixel(x + 1, y).0[0] == 255
                && a_padded.get_pixel(x, y - 1).0[0] == 255
                && a_padded.get_pixel(x, y + 1).0[0] == 255
            {
                eroded_a.put_pixel(x, y, image::Luma([255]));
            }
        }
    }

    //Diferença da imagem original
    let iter = eroded_a.as_mut().iter_mut().zip(a_padded.as_raw().iter());

    for (eroded_a, &a_padded) in iter {
        if a_padded == 255 && *eroded_a == 0 {
            *eroded_a = 255;
        } else {
            *eroded_a = 0;
        }
    }

    for y in 1..(h + 1) {
        for x in 1..(w + 1) {
            b.put_pixel(x, y, image::Luma([eroded_a.get_pixel(x - 1, y - 1).0[0]]));
        }
    }
}

fn border_follower(img: &GrayImage) -> Vec<Vec<(u32, u32)>> {
    let (w, h) = img.dimensions();

    let mut visited = vec![false; (w * h) as usize];

    let mut objs_borders: Vec<Vec<(u32, u32)>> = Vec::new();

    let idx = |x: u32, y: u32| (y * w + x) as usize;

    let inside = |x: i32, y: i32| x >= 0 && x < w as i32 && y >= 0 && y < h as i32;

    let neighbors: [(i32, i32); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];

    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y).0[0] != 255 || visited[idx(x, y)] {
                continue;
            }

            let mut queue = vec![(x, y)];
            visited[idx(x, y)] = true;
            let mut upper_left = (x, y);
            let mut pos = 0;

            while pos < queue.len() {
                let (atual_x, atual_y) = queue[pos];
                pos += 1;

                if (atual_y, atual_x) < (upper_left.1, upper_left.0) {
                    upper_left = (atual_x, atual_y);
                }

                for &(dx, dy) in &neighbors {
                    let nx = atual_x as i32 + dx;
                    let ny = atual_y as i32 + dy;

                    if inside(nx, ny) {
                        if img.get_pixel(nx as u32, ny as u32).0[0] == 255
                            && !visited[idx(nx as u32, ny as u32)]
                        {
                            visited[idx(nx as u32, ny as u32)] = true;
                            queue.push((nx as u32, ny as u32));
                        }
                    }
                }
            }

            let mut border = vec![upper_left];
            let mut b = upper_left; // Pixel corrente
            let mut c;

            let first = (0..8).find_map(|i| {
                let nx = b.0 as i32 + neighbors[i].0;
                let ny = b.1 as i32 + neighbors[i].1;
                if inside(nx, ny) && img.get_pixel(nx as u32, ny as u32).0[0] == 255 {
                    let prev = (i + 7) % 8;
                    Some((
                        (nx as u32, ny as u32),
                        (
                            (b.0 as i32 + neighbors[prev].0) as u32,
                            (b.1 as i32 + neighbors[prev].1) as u32,
                        ),
                    ))
                } else {
                    None
                }
            });

            if let Some((first_b, first_c)) = first {
                b = first_b;
                c = first_c;
                border.push(b);

                while b != upper_left {
                    let indice_c = neighbors
                        .iter()
                        .position(|&neighbor| {
                            b.0 as i32 + neighbor.0 == c.0 as i32
                                && b.1 as i32 + neighbor.1 == c.1 as i32
                        })
                        .unwrap_or(0);

                    let next = (0..8).find_map(|offset| {
                        let i = (indice_c + offset) % 8;
                        let nx = b.0 as i32 + neighbors[i].0;
                        let ny = b.1 as i32 + neighbors[i].1;
                        if inside(nx, ny) && img.get_pixel(nx as u32, ny as u32).0[0] == 255 {
                            let prev = (i + 7) % 8;
                            Some((
                                (nx as u32, ny as u32),
                                (
                                    (b.0 as i32 + neighbors[prev].0) as u32,
                                    (b.1 as i32 + neighbors[prev].1) as u32,
                                ),
                            ))
                        } else {
                            None
                        }
                    });

                    let Some((next_b, next_c)) = next else {
                        break;
                    };
                    c = next_c;
                    b = next_b;
                    border.push(b);

                    if border.len() > (w as usize * h as usize) + 1 {
                        break;
                    }
                }
            }

            if border.len() > 700 {
                objs_borders.push(border);
            }
        }
    }

    objs_borders
}

pub fn process_image(image: &DynamicImage) -> Vec<Vec<(u32, u32)>> {
    let mut binarized= prepare_leaf_mask(image, 100.0, 1);
    let (w, h) = binarized.dimensions();
    let mut border_mask_image = GrayImage::from_pixel(w + 2, h + 2, Luma([0]));
    border_mask(&mut binarized, &mut border_mask_image, w, h);

    let border_mask_image = image::imageops::crop_imm(&border_mask_image, 1, 1, w, h).to_image();

    let borders = border_follower(&border_mask_image);

    borders
}

#[cfg(test)]
mod tests {
    use super::{GrayImage, Luma, otsu, otsu_threshold};

    #[test]
    fn otsu_uses_a_separate_threshold_for_each_block() {
        let mut image = GrayImage::from_fn(256, 128, |x, _| {
            let value = match (x / 128, x % 128 < 64) {
                (0, true) => 10,
                (0, false) => 20,
                (_, true) => 100,
                (_, false) => 110,
            };
            Luma([value])
        });

        otsu(&mut image);

        assert_eq!(image.get_pixel(0, 0)[0], 255);
        assert_eq!(image.get_pixel(64, 0)[0], 0);
        assert_eq!(image.get_pixel(128, 0)[0], 255);
        assert_eq!(image.get_pixel(192, 0)[0], 0);
    }

    #[test]
    fn otsu_threshold_handles_uniform_block() {
        let image = GrayImage::from_pixel(1, 1, Luma([42]));

        assert_eq!(otsu_threshold(&image, 0, 0, 1, 1), 0);
    }

    #[test]
    fn otsu_processes_partial_edge_blocks() {
        let mut image = GrayImage::from_fn(129, 1, |x, _| {
            Luma([if x < 64 {
                10
            } else if x < 128 {
                20
            } else {
                42
            }])
        });

        otsu(&mut image);

        assert_eq!(image.get_pixel(128, 0)[0], 0);
    }
}
