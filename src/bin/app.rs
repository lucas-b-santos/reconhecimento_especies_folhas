#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // hide console window on Windows in release

use std::{collections::HashMap, error::Error, path::PathBuf};
use trabalho_folhas::pipeline::{
    feature_extraction::extract_leaf_features,
    process_image,
    train::{StandardScaler, predict_sample, train_model},
};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use image::{ImageFormat, RgbaImage};
use smartcore::{
    ensemble::random_forest_classifier::RandomForestClassifier, linalg::basic::matrix::DenseMatrix,
};

type LeafModel = RandomForestClassifier<f64, u32, DenseMatrix<f64>, Vec<u32>>;

const BBOX_THICKNESS: u32 = 3;

fn border_bounds(border: &[(u32, u32)]) -> Option<(u32, u32, u32, u32)> {
    if border.is_empty() {
        return None;
    }

    Some(border.iter().fold(
        (u32::MAX, u32::MAX, 0, 0),
        |(min_x, min_y, max_x, max_y), &(x, y)| {
            (min_x.min(x), min_y.min(y), max_x.max(x), max_y.max(y))
        },
    ))
}

fn draw_bounding_box(image: &mut RgbaImage, border: &[(u32, u32)]) {
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return;
    }

    let Some((min_x, min_y, max_x, max_y)) = border_bounds(border) else {
        return;
    };
    let color = image::Rgba([255, 0, 0, 255]);

    for offset in 0..BBOX_THICKNESS {
        let left = min_x.saturating_add(offset).min(max_x);
        let right = max_x.saturating_sub(offset).max(min_x);
        let top = min_y.saturating_add(offset).min(max_y);
        let bottom = max_y.saturating_sub(offset).max(min_y);

        for x in left..=right {
            if x < width {
                if top < height {
                    image.put_pixel(x, top, color);
                }
                if bottom < height {
                    image.put_pixel(x, bottom, color);
                }
            }
        }
        for y in top..=bottom {
            if y < height {
                if left < width {
                    image.put_pixel(left, y, color);
                }
                if right < width {
                    image.put_pixel(right, y, color);
                }
            }
        }
    }
}

enum ObjectPrediction {
    Predicted(String),
    FeaturesUnavailable,
    Failed(String),
}

struct LoadedImage {
    path: PathBuf,
    original: RgbaImage,
    displayed: RgbaImage,
    texture: Option<TextureHandle>,
    borders: Vec<Vec<(u32, u32)>>,
    predictions: Vec<ObjectPrediction>,
    current_obj: usize,
}

struct ImageBrowser {
    model: LeafModel,
    scaler: StandardScaler,
    images: Vec<LoadedImage>,
    selected: usize,
    status: String,
    obj_info: String,
    prediction_info: String,
    class_map: HashMap<String, String>,
}

impl ImageBrowser {
    fn new(_cc: &eframe::CreationContext<'_>, model: LeafModel, scaler: StandardScaler) -> Self {
        Self {
            model,
            scaler,
            images: Vec::new(),
            selected: 0,
            status: "Nenhuma imagem carregada".to_owned(),
            obj_info: "".to_owned(),
            prediction_info: "".to_owned(),
            class_map: HashMap::from([
                ("araca".to_owned(), "Araça".to_owned()),
                ("folhado".to_owned(), "Folhado".to_owned()),
                ("quaresmeira".to_owned(), "Quaresmeira".to_owned()),
                ("pessegueiro".to_owned(), "Pessegueiro".to_owned()),
                ("coleus".to_owned(), "Coleus".to_owned()),
                ("uva_do_mato".to_owned(), "Uva do Mato".to_owned()),
            ]),
        }
    }

    fn current(&self) -> Option<&LoadedImage> {
        self.images.get(self.selected)
    }

    fn current_mut(&mut self) -> Option<&mut LoadedImage> {
        self.images.get_mut(self.selected)
    }

    fn load_images(&mut self, paths: Vec<PathBuf>) {
        let mut loaded = Vec::new();
        let mut errors = Vec::new();

        for path in paths {
            match image::open(&path) {
                Ok(image) => {
                    let borders = process_image(&image);
                    let predictions = borders
                        .iter()
                        .enumerate()
                        .map(|(index, border)| {
                            let Some(features) = extract_leaf_features(&image, border) else {
                                return ObjectPrediction::FeaturesUnavailable;
                            };

                            match predict_sample(&self.model, &self.scaler, &features.to_vec()) {
                                Ok(class_name) => {
                                    ObjectPrediction::Predicted(class_name.to_owned())
                                }
                                Err(error) => {
                                    errors.push(format!(
                                        "Falha ao prever objeto {} em {}: {error}",
                                        index + 1,
                                        path.display()
                                    ));
                                    ObjectPrediction::Failed(error.to_string())
                                }
                            }
                        })
                        .collect();
                    let rgba = image.to_rgba8();
                    loaded.push(LoadedImage {
                        path,
                        original: rgba.clone(),
                        displayed: rgba,
                        texture: None,
                        borders,
                        predictions,
                        current_obj: 0,
                    });
                }
                Err(error) => errors.push(format!("{}: {error}", path.display())),
            }
        }

        self.images = loaded;
        self.set_selected(0);
        self.status = if errors.is_empty() {
            format!("{} imagem(ns) carregada(s)", self.images.len())
        } else {
            format!(
                "{} imagem(ns) carregada(s); avisos: {}",
                self.images.len(),
                errors.join("; ")
            )
        };
    }

    fn set_selected(&mut self, index: usize) {
        if index < self.images.len() {
            self.selected = index;
        }
        self.set_obj(0);
    }

    fn set_obj(&mut self, obj: usize) {
        let class_map = self.class_map.clone();
        let (obj_info, prediction_info) = if let Some(image) = self.current_mut() {
            image.displayed = image.original.clone();
            image.texture = None;

            if let Some(border) = image.borders.get(obj) {
                image.current_obj = obj;
                draw_bounding_box(&mut image.displayed, border);
                let obj_info = format!(
                    "Objeto {}/{} ({} pixels)",
                    obj + 1,
                    image.borders.len(),
                    border.len()
                );
                let prediction_info = match &image.predictions[obj] {
                    ObjectPrediction::Predicted(class_name) => {
                        let translated_class = class_map
                            .get(class_name)
                            .cloned()
                            .unwrap_or_else(|| class_name.clone());
                        format!("Classe prevista: {translated_class}")
                    }
                    ObjectPrediction::FeaturesUnavailable => {
                        "Classe não disponível: não foi possível extrair as características"
                            .to_owned()
                    }
                    ObjectPrediction::Failed(error) => {
                        format!("Falha na previsão: {error}")
                    }
                };
                (obj_info, prediction_info)
            } else {
                image.current_obj = 0;
                (
                    "Nenhum objeto detectado".to_owned(),
                    "Nenhuma classe prevista".to_owned(),
                )
            }
        } else {
            ("".to_owned(), "".to_owned())
        };
        self.obj_info = obj_info;
        self.prediction_info = prediction_info;
    }

    fn texture_for_current(&mut self, ctx: &egui::Context) -> Option<&TextureHandle> {
        let image = self.current_mut()?;

        if image.texture.is_none() {
            let rgba = &image.displayed;
            let size = [rgba.width() as usize, rgba.height() as usize];
            let color_image = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            image.texture = Some(ctx.load_texture(
                image.path.to_string_lossy(),
                color_image,
                TextureOptions::LINEAR,
            ));
        }

        image.texture.as_ref()
    }

    fn save_current(&mut self) {
        let Some(image) = self.current() else {
            return;
        };

        let Some(path) = rfd::FileDialog::new()
            .set_file_name("imagem-processada.png")
            .add_filter("PNG", &["png"])
            .add_filter("JPEG", &["jpg", "jpeg"])
            .save_file()
        else {
            return;
        };

        let format = match path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("jpg" | "jpeg") => ImageFormat::Jpeg,
            _ => ImageFormat::Png,
        };

        match image.displayed.save_with_format(&path, format) {
            Ok(()) => self.status = format!("Imagem salva em {}", path.display()),
            Err(error) => self.status = format!("Erro ao salvar imagem: {error}"),
        }
    }
}

impl eframe::App for ImageBrowser {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Carregar imagens").clicked()
                    && let Some(paths) = rfd::FileDialog::new()
                        .add_filter("Imagens", &["png", "jpg", "jpeg", "bmp", "gif", "webp"])
                        .pick_files()
                {
                    self.load_images(paths);
                }

                let has_image = !self.images.is_empty();
                ui.add_enabled_ui(has_image, |ui| {
                    if ui.button("Anterior").clicked() {
                        let new_selected = self.selected.saturating_sub(1);
                        self.set_selected(new_selected);
                    }
                    if ui.button("Próxima").clicked() {
                        let new_selected = (self.selected + 1).min(self.images.len() - 1);
                        self.set_selected(new_selected);
                    }

                    if ui.button("Salvar como...").clicked() {
                        self.save_current();
                    }
                });
            });
        });

        egui::SidePanel::left("image_list")
            .resizable(true)
            .default_width(220.0)
            .show(ctx, |ui| {
                ui.heading("Imagens");
                ui.separator();

                let mut clicked_index = None;
                for (index, image) in self.images.iter().enumerate() {
                    let name = image
                        .path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("imagem");
                    if ui
                        .selectable_label(self.selected == index, format!("{index}: {name}"))
                        .clicked()
                    {
                        clicked_index = Some(index);
                    }
                }

                if let Some(index) = clicked_index {
                    self.set_selected(index);
                }
            });

        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.label(&self.status);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(current) = self.current() else {
                ui.centered_and_justified(|ui| {
                    ui.label("Clique em “Carregar imagens” para começar.");
                });
                return;
            };

            let name = current
                .path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("imagem");
            let dimensions = current.displayed.dimensions();
            let total_objs = current.borders.len();
            ui.heading(format!(
                "{} ({}/{})",
                name,
                self.selected + 1,
                self.images.len()
            ));

            ui.label(format!("{} × {} px", dimensions.0, dimensions.1));
            ui.label(format!("Num. de Objetos: {}", total_objs));
            ui.separator();

            if ui.button("Alternar Objeto").clicked() {
                let next_obj = self.current().and_then(|image| {
                    (!image.borders.is_empty())
                        .then_some((image.current_obj + 1) % image.borders.len())
                });
                if let Some(next_obj) = next_obj {
                    self.set_obj(next_obj);
                }
            }

            ui.label(&self.prediction_info);
            ui.separator();

            if let Some(texture) = self.texture_for_current(ctx) {
                let available = ui.available_size();
                let image_size = texture.size_vec2();
                let scale = (available.x / image_size.x)
                    .min(available.y / image_size.y)
                    .min(1.0);
                ui.add(egui::Image::from_texture(texture).fit_to_exact_size(image_size * scale));
            }
        });
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let (model, scaler) = train_model()?;
    eframe::run_native(
        "Navegador de imagens",
        eframe::NativeOptions::default(),
        Box::new(move |cc| Ok(Box::new(ImageBrowser::new(cc, model, scaler)))),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::draw_bounding_box;
    use image::{Rgba, RgbaImage};

    #[test]
    fn bounding_box_is_drawn_around_the_border_extent() {
        let mut image = RgbaImage::from_pixel(12, 12, Rgba([0, 0, 0, 255]));

        draw_bounding_box(&mut image, &[(1, 1), (10, 10)]);

        assert_eq!(image.get_pixel(1, 1), &Rgba([255, 0, 0, 255]));
        assert_eq!(image.get_pixel(2, 5), &Rgba([255, 0, 0, 255]));
        assert_eq!(image.get_pixel(5, 5), &Rgba([0, 0, 0, 255]));
    }
}
