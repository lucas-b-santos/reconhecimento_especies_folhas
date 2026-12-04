use image::{DynamicImage, RgbImage};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct LeafFeatures {
    pub compactness: f64,
    pub circularity: f64,
    pub eccentricity: f64,
    pub rectangularity: f64,
    pub radial_cv: f64, // coeficiente de variação do raio ao centroide
    pub mean_r_norm: f64,
    pub mean_g_norm: f64,
    pub mean_b_norm: f64,
    pub std_luma: f64,
    pub std_r_norm: f64,
}

impl LeafFeatures {
    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.compactness,
            self.circularity,
            self.eccentricity,
            self.rectangularity,
            self.radial_cv,
            self.mean_r_norm,
            self.mean_g_norm,
            self.mean_b_norm,
            self.std_luma,
            self.std_r_norm,
        ]
    }
}

/// Extrai descritores invariantes de forma, borda e cor interna para uma folha.
/// `border` deve estar nas coordenadas da própria `img` (sem offset de padding).
pub fn extract_leaf_features(img: &DynamicImage, border: &[(u32, u32)]) -> Option<LeafFeatures> {
    if border.len() < 10 {
        return None;
    }

    let rgb: RgbImage = img.to_rgb8();
    let (img_w, img_h) = rgb.dimensions();

    // 1. Perímetro ponderado (1 para ortogonal, sqrt(2) para diagonal)
    let mut perimeter = 0.0_f64;
    for i in 0..border.len() {
        let (x1, y1) = border[i];
        let (x2, y2) = border[(i + 1) % border.len()];
        let dx = (x1 as i64 - x2 as i64).abs();
        let dy = (y1 as i64 - y2 as i64).abs();
        perimeter += if dx == 1 && dy == 1 {
            std::f64::consts::SQRT_2
        } else {
            ((dx * dx + dy * dy) as f64).sqrt().max(1.0)
        };
    }

    // 2. Bounding box local com margem de 1 pixel para preencher o interior da folha
    let min_x = border.iter().map(|p| p.0).min()?;
    let max_x = border.iter().map(|p| p.0).max()?;
    let min_y = border.iter().map(|p| p.1).min()?;
    let max_y = border.iter().map(|p| p.1).max()?;

    let local_w = (max_x - min_x + 3) as usize;
    let local_h = (max_y - min_y + 3) as usize;

    let mut is_border = vec![false; local_w * local_h];
    for &(bx, by) in border {
        let lx = (bx - min_x + 1) as usize;
        let ly = (by - min_y + 1) as usize;
        is_border[ly * local_w + lx] = true;
    }

    // Flood-fill externo (4-conectado) a partir de (0, 0)
    let mut outside = vec![false; local_w * local_h];
    let mut queue = VecDeque::new();
    outside[0] = true;
    queue.push_back((0usize, 0usize));

    while let Some((cx, cy)) = queue.pop_front() {
        for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 0 && nx < local_w as isize && ny >= 0 && ny < local_h as isize {
                let (ux, uy) = (nx as usize, ny as usize);
                let idx = uy * local_w + ux;
                if !outside[idx] && !is_border[idx] {
                    outside[idx] = true;
                    queue.push_back((ux, uy));
                }
            }
        }
    }

    // 3. Coleta pixels da região da folha (interior + borda) e estatísticas de cor/momentos
    let mut region_pts: Vec<(f64, f64)> = Vec::new();
    let mut sum_rn = 0.0;
    let mut sum_gn = 0.0;
    let mut sum_bn = 0.0;
    let mut sum_rn2 = 0.0;
    let mut sum_luma = 0.0;
    let mut sum_luma2 = 0.0;

    for ly in 1..(local_h - 1) {
        for lx in 1..(local_w - 1) {
            let idx = ly * local_w + lx;
            if !outside[idx] {
                let gx = min_x + (lx as u32) - 1;
                let gy = min_y + (ly as u32) - 1;
                if gx < img_w && gy < img_h {
                    region_pts.push((gx as f64, gy as f64));
                    let p = rgb.get_pixel(gx, gy);
                    let r = p[0] as f64;
                    let g = p[1] as f64;
                    let b = p[2] as f64;
                    let s = (r + g + b).max(1.0);

                    let rn = r / s;
                    let gn = g / s;
                    let bn = b / s;
                    let luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;

                    sum_rn += rn;
                    sum_gn += gn;
                    sum_bn += bn;
                    sum_rn2 += rn * rn;
                    sum_luma += luma;
                    sum_luma2 += luma * luma;
                }
            }
        }
    }

    let area = region_pts.len() as f64;
    if area < 10.0 {
        return None;
    }

    // 4. Centroide, momentos centrais, excentricidade e retângulo envolvente orientado
    let cx = region_pts.iter().map(|p| p.0).sum::<f64>() / area;
    let cy = region_pts.iter().map(|p| p.1).sum::<f64>() / area;

    let mut mu20 = 0.0;
    let mut mu02 = 0.0;
    let mut mu11 = 0.0;
    for &(x, y) in &region_pts {
        let dx = x - cx;
        let dy = y - cy;
        mu20 += dx * dx;
        mu02 += dy * dy;
        mu11 += dx * dy;
    }
    mu20 /= area;
    mu02 /= area;
    mu11 /= area;

    let common = ((mu20 - mu02).powi(2) + 4.0 * mu11.powi(2)).sqrt();
    let lambda1 = ((mu20 + mu02 + common) / 2.0).max(1e-9);
    let lambda2 = ((mu20 + mu02 - common) / 2.0).max(0.0);
    let eccentricity = (1.0 - (lambda2 / lambda1)).max(0.0).sqrt();

    // Orientação principal para retângulo envolvente orientado (invariante à rotação)
    let theta = 0.5 * (2.0 * mu11).atan2(mu20 - mu02);
    let (cos_t, sin_t) = (theta.cos(), theta.sin());
    let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);

    for &(bx, by) in border {
        let dx = bx as f64 - cx;
        let dy = by as f64 - cy;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let obb_area = ((max_u - min_u) * (max_v - min_v)).max(1.0);
    let rectangularity = (area / obb_area).clamp(0.0, 1.0);

    // 5. Assinatura radial da borda ao centroide
    let radii: Vec<f64> = border
        .iter()
        .map(|&(bx, by)| ((bx as f64 - cx).powi(2) + (by as f64 - cy).powi(2)).sqrt())
        .collect();
    let mean_r = radii.iter().sum::<f64>() / (radii.len() as f64);
    let var_r = radii.iter().map(|r| (r - mean_r).powi(2)).sum::<f64>() / (radii.len() as f64);
    let radial_cv = var_r.sqrt() / mean_r.max(1e-6);

    let compactness = (perimeter * perimeter) / (4.0 * std::f64::consts::PI * area);
    let circularity = (4.0 * std::f64::consts::PI * area) / (perimeter * perimeter);

    let mean_rn = sum_rn / area;
    let var_rn = (sum_rn2 / area - mean_rn * mean_rn).max(0.0);
    let mean_luma = sum_luma / area;
    let var_luma = (sum_luma2 / area - mean_luma * mean_luma).max(0.0);

    Some(LeafFeatures {
        compactness,
        circularity,
        eccentricity,
        rectangularity,
        radial_cv,
        mean_r_norm: mean_rn,
        mean_g_norm: sum_gn / area,
        mean_b_norm: sum_bn / area,
        std_luma: var_luma.sqrt(),
        std_r_norm: var_rn.sqrt(),
    })
}use image::{DynamicImage, RgbImage};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct LeafFeatures {
    pub compactness: f64,
    pub circularity: f64,
    pub eccentricity: f64,
    pub rectangularity: f64,
    pub radial_cv: f64, // coeficiente de variação do raio ao centroide
    pub mean_r_norm: f64,
    pub mean_g_norm: f64,
    pub mean_b_norm: f64,
    pub std_luma: f64,
    pub std_r_norm: f64,
}

impl LeafFeatures {
    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.compactness,
            self.circularity,
            self.eccentricity,
            self.rectangularity,
            self.radial_cv,
            self.mean_r_norm,
            self.mean_g_norm,
            self.mean_b_norm,
            self.std_luma,
            self.std_r_norm,
        ]
    }
}

/// Extrai descritores invariantes de forma, borda e cor interna para uma folha.
/// `border` deve estar nas coordenadas da própria `img` (sem offset de padding).
pub fn extract_leaf_features(img: &DynamicImage, border: &[(u32, u32)]) -> Option<LeafFeatures> {
    if border.len() < 10 {
        return None;
    }

    let rgb: RgbImage = img.to_rgb8();
    let (img_w, img_h) = rgb.dimensions();

    // 1. Perímetro ponderado (1 para ortogonal, sqrt(2) para diagonal)
    let mut perimeter = 0.0_f64;
    for i in 0..border.len() {
        let (x1, y1) = border[i];
        let (x2, y2) = border[(i + 1) % border.len()];
        let dx = (x1 as i64 - x2 as i64).abs();
        let dy = (y1 as i64 - y2 as i64).abs();
        perimeter += if dx == 1 && dy == 1 {
            std::f64::consts::SQRT_2
        } else {
            ((dx * dx + dy * dy) as f64).sqrt().max(1.0)
        };
    }

    // 2. Bounding box local com margem de 1 pixel para preencher o interior da folha
    let min_x = border.iter().map(|p| p.0).min()?;
    let max_x = border.iter().map(|p| p.0).max()?;
    let min_y = border.iter().map(|p| p.1).min()?;
    let max_y = border.iter().map(|p| p.1).max()?;

    let local_w = (max_x - min_x + 3) as usize;
    let local_h = (max_y - min_y + 3) as usize;

    let mut is_border = vec![false; local_w * local_h];
    for &(bx, by) in border {
        let lx = (bx - min_x + 1) as usize;
        let ly = (by - min_y + 1) as usize;
        is_border[ly * local_w + lx] = true;
    }

    // Flood-fill externo (4-conectado) a partir de (0, 0)
    let mut outside = vec![false; local_w * local_h];
    let mut queue = VecDeque::new();
    outside[0] = true;
    queue.push_back((0usize, 0usize));

    while let Some((cx, cy)) = queue.pop_front() {
        for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 0 && nx < local_w as isize && ny >= 0 && ny < local_h as isize {
                let (ux, uy) = (nx as usize, ny as usize);
                let idx = uy * local_w + ux;
                if !outside[idx] && !is_border[idx] {
                    outside[idx] = true;
                    queue.push_back((ux, uy));
                }
            }
        }
    }

    // 3. Coleta pixels da região da folha (interior + borda) e estatísticas de cor/momentos
    let mut region_pts: Vec<(f64, f64)> = Vec::new();
    let mut sum_rn = 0.0;
    let mut sum_gn = 0.0;
    let mut sum_bn = 0.0;
    let mut sum_rn2 = 0.0;
    let mut sum_luma = 0.0;
    let mut sum_luma2 = 0.0;

    for ly in 1..(local_h - 1) {
        for lx in 1..(local_w - 1) {
            let idx = ly * local_w + lx;
            if !outside[idx] {
                let gx = min_x + (lx as u32) - 1;
                let gy = min_y + (ly as u32) - 1;
                if gx < img_w && gy < img_h {
                    region_pts.push((gx as f64, gy as f64));
                    let p = rgb.get_pixel(gx, gy);
                    let r = p[0] as f64;
                    let g = p[1] as f64;
                    let b = p[2] as f64;
                    let s = (r + g + b).max(1.0);

                    let rn = r / s;
                    let gn = g / s;
                    let bn = b / s;
                    let luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;

                    sum_rn += rn;
                    sum_gn += gn;
                    sum_bn += bn;
                    sum_rn2 += rn * rn;
                    sum_luma += luma;
                    sum_luma2 += luma * luma;
                }
            }
        }
    }

    let area = region_pts.len() as f64;
    if area < 10.0 {
        return None;
    }

    // 4. Centroide, momentos centrais, excentricidade e retângulo envolvente orientado
    let cx = region_pts.iter().map(|p| p.0).sum::<f64>() / area;
    let cy = region_pts.iter().map(|p| p.1).sum::<f64>() / area;

    let mut mu20 = 0.0;
    let mut mu02 = 0.0;
    let mut mu11 = 0.0;
    for &(x, y) in &region_pts {
        let dx = x - cx;
        let dy = y - cy;
        mu20 += dx * dx;
        mu02 += dy * dy;
        mu11 += dx * dy;
    }
    mu20 /= area;
    mu02 /= area;
    mu11 /= area;

    let common = ((mu20 - mu02).powi(2) + 4.0 * mu11.powi(2)).sqrt();
    let lambda1 = ((mu20 + mu02 + common) / 2.0).max(1e-9);
    let lambda2 = ((mu20 + mu02 - common) / 2.0).max(0.0);
    let eccentricity = (1.0 - (lambda2 / lambda1)).max(0.0).sqrt();

    // Orientação principal para retângulo envolvente orientado (invariante à rotação)
    let theta = 0.5 * (2.0 * mu11).atan2(mu20 - mu02);
    let (cos_t, sin_t) = (theta.cos(), theta.sin());
    let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);

    for &(bx, by) in border {
        let dx = bx as f64 - cx;
        let dy = by as f64 - cy;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let obb_area = ((max_u - min_u) * (max_v - min_v)).max(1.0);
    let rectangularity = (area / obb_area).clamp(0.0, 1.0);

    // 5. Assinatura radial da borda ao centroide
    let radii: Vec<f64> = border
        .iter()
        .map(|&(bx, by)| ((bx as f64 - cx).powi(2) + (by as f64 - cy).powi(2)).sqrt())
        .collect();
    let mean_r = radii.iter().sum::<f64>() / (radii.len() as f64);
    let var_r = radii.iter().map(|r| (r - mean_r).powi(2)).sum::<f64>() / (radii.len() as f64);
    let radial_cv = var_r.sqrt() / mean_r.max(1e-6);

    let compactness = (perimeter * perimeter) / (4.0 * std::f64::consts::PI * area);
    let circularity = (4.0 * std::f64::consts::PI * area) / (perimeter * perimeter);

    let mean_rn = sum_rn / area;
    let var_rn = (sum_rn2 / area - mean_rn * mean_rn).max(0.0);
    let mean_luma = sum_luma / area;
    let var_luma = (sum_luma2 / area - mean_luma * mean_luma).max(0.0);

    Some(LeafFeatures {
        compactness,
        circularity,
        eccentricity,
        rectangularity,
        radial_cv,
        mean_r_norm: mean_rn,
        mean_g_norm: sum_gn / area,
        mean_b_norm: sum_bn / area,
        std_luma: var_luma.sqrt(),
        std_r_norm: var_rn.sqrt(),
    })
}