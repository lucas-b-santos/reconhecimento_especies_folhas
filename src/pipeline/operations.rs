use image::{DynamicImage, GrayImage, Rgb, RgbImage};
use std::collections::VecDeque;
use std::path::Path;

fn median_u8(values: &mut [u8]) -> u8 {
    values.sort_unstable();
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        ((values[mid - 1] as u16 + values[mid] as u16) / 2) as u8
    } else {
        values[mid]
    }
}

/// Estima a cor RGB dominante do fundo a partir dos píxeis periféricos da imagem.
fn estimate_background_rgb(img: &RgbImage, border_margin: u32) -> Rgb<f64> {
    let (w, h) = img.dimensions();
    let margin = border_margin.min(w / 4).min(h / 4).max(1);

    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();

    for y in 0..h {
        for x in 0..w {
            if x < margin || x >= w - margin || y < margin || y >= h - margin {
                let p = img.get_pixel(x, y);
                rs.push(p[0]);
                gs.push(p[1]);
                bs.push(p[2]);
            }
        }
    }

    if rs.is_empty() {
        return Rgb([255.0, 255.0, 255.0]);
    }

    Rgb([
        median_u8(&mut rs) as f64,
        median_u8(&mut gs) as f64,
        median_u8(&mut bs) as f64,
    ])
}

/// Gera máscara binária (255 = folha, 0 = fundo) pela distância euclidiana em RGB ao fundo.
fn mask_by_background_distance(
    img: &RgbImage,
    bg: Rgb<f64>,
    dist_threshold: f64,
) -> GrayImage {
    let (w, h) = img.dimensions();
    let mut mask = GrayImage::new(w, h);

    for (x, y, p) in img.enumerate_pixels() {
        let dr = p[0] as f64 - bg[0];
        let dg = p[1] as f64 - bg[1];
        let db = p[2] as f64 - bg[2];
        let dist = (dr * dr + dg * dg + db * db).sqrt();

        let val = if dist >= dist_threshold { 255 } else { 0 };
        mask.put_pixel(x, y, image::Luma([val]));
    }

    mask
}

/// Dilatação binária simples com elemento estruturante quadrado (raio `radius`, 8-conectado).
fn dilate_binary(mask: &GrayImage, radius: i32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let mut out = GrayImage::new(w, h);

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut active = false;
            'outer: for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                        if mask.get_pixel(nx as u32, ny as u32)[0] > 0 {
                            active = true;
                            break 'outer;
                        }
                    }
                }
            }
            out.put_pixel(x as u32, y as u32, image::Luma([if active { 255 } else { 0 }]));
        }
    }

    out
}

/// Erosão binária simples com elemento estruturante quadrado (raio `radius`, 8-conectado).
fn erode_binary(mask: &GrayImage, radius: i32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let mut out = GrayImage::new(w, h);

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut all_active = true;
            'outer: for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                        all_active = false;
                        break 'outer;
                    }
                    if mask.get_pixel(nx as u32, ny as u32)[0] == 0 {
                        all_active = false;
                        break 'outer;
                    }
                }
            }
            out.put_pixel(
                x as u32,
                y as u32,
                image::Luma([if all_active { 255 } else { 0 }]),
            );
        }
    }

    out
}

/// Fechamento morfológico: dilatação seguida de erosão (liga bordas serrilhadas e evita "comer" a borda).
fn closing_binary(mask: &GrayImage, radius: i32) -> GrayImage {
    let dilated = dilate_binary(mask, radius);
    erode_binary(&dilated, radius)
}

/// Preenche buracos fechados dentro da máscara binária via inundação a partir das bordas da imagem.
fn fill_holes_binary(mask: &GrayImage) -> GrayImage {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 {
        return mask.clone();
    }

    let mut reachable_bg = vec![false; (w * h) as usize];
    let mut queue = VecDeque::new();

    let idx = |x: u32, y: u32| -> usize { (y * w + x) as usize };

    // Semeia todos os píxeis de borda que não pertencem ao foreground (mask == 0)
    for x in 0..w {
        for y in [0, h - 1] {
            let i = idx(x, y);
            if mask.get_pixel(x, y)[0] == 0 && !reachable_bg[i] {
                reachable_bg[i] = true;
                queue.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            let i = idx(x, y);
            if mask.get_pixel(x, y)[0] == 0 && !reachable_bg[i] {
                reachable_bg[i] = true;
                queue.push_back((x, y));
            }
        }
    }

    // 4-conectividade para o fundo externo não vazar por frestas diagonais de 1 px
    let dirs: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    while let Some((x, y)) = queue.pop_front() {
        for (dx, dy) in dirs {
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                let (ux, uy) = (nx as u32, ny as u32);
                let i = idx(ux, uy);
                if !reachable_bg[i] && mask.get_pixel(ux, uy)[0] == 0 {
                    reachable_bg[i] = true;
                    queue.push_back((ux, uy));
                }
            }
        }
    }

    // Tudo que não é fundo alcançável pela borda vira foreground (preenche buracos internos)
    let mut filled = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = idx(x, y);
            let val = if reachable_bg[i] { 0 } else { 255 };
            filled.put_pixel(x, y, image::Luma([val]));
        }
    }

    filled
}

/// Prepara a máscara limpa da folha antes da extração morfológica da fronteira e do seguidor.
pub fn prepare_leaf_mask(img: &DynamicImage, dist_threshold: f64, close_radius: i32) -> GrayImage {
    let rgb = img.to_rgb8();
    let bg = estimate_background_rgb(&rgb, 15);
    let raw_mask = mask_by_background_distance(&rgb, bg, dist_threshold);
    let closed = closing_binary(&raw_mask, close_radius);
    let filled = fill_holes_binary(&closed);
    filled
}