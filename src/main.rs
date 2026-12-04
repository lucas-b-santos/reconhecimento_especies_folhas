use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};
pub mod pipeline;
use pipeline::process_image;

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use image::{DynamicImage, GenericImageView, ImageFormat, RgbaImage};

const CROP_PADDING: u32 = 10;

fn bbox_with_padding(
    border: &[(u32, u32)],
    image_width: u32,
    image_height: u32,
) -> Option<(u32, u32, u32, u32)> {
    if border.is_empty() || image_width == 0 || image_height == 0 {
        return None;
    }

    let (min_x, max_x, min_y, max_y) = border.iter().fold(
        (u32::MAX, 0, u32::MAX, 0),
        |(min_x, max_x, min_y, max_y), &(x, y)| {
            (min_x.min(x), max_x.max(x), min_y.min(y), max_y.max(y))
        },
    );

    // The border coordinates include the one-pixel padding used by the pipeline.
    let min_x = min_x.saturating_sub(1).min(image_width - 1);
    let max_x = max_x.saturating_sub(1).min(image_width - 1);
    let min_y = min_y.saturating_sub(1).min(image_height - 1);
    let max_y = max_y.saturating_sub(1).min(image_height - 1);

    let left = min_x.saturating_sub(CROP_PADDING);
    let top = min_y.saturating_sub(CROP_PADDING);
    let right = max_x.saturating_add(CROP_PADDING).min(image_width - 1);
    let bottom = max_y.saturating_add(CROP_PADDING).min(image_height - 1);

    Some((left, top, right - left + 1, bottom - top + 1))
}

fn process_directory(directory: &Path) -> Result<(), Box<dyn Error>> {
    if !directory.is_dir() {
        return Err(format!("{} não é um diretório", directory.display()).into());
    }

    let mut image_paths = fs::read_dir(directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    image_paths.retain(|path| {
        path.is_file()
            && path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("bmp"))
    });
    image_paths.sort();

    let output_directory = directory.join("recortes");
    fs::create_dir_all(&output_directory)?;

    let mut crop_count = 0;
    for path in &image_paths {
        let image = match image::open(path) {
            Ok(image) => image,
            Err(error) => {
                eprintln!("Falha ao abrir {}: {error}", path.display());
                continue;
            }
        };

        let borders = process_image(&image);
        let (image_width, image_height) = image.dimensions();
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            eprintln!(
                "Não foi possível obter o nome do arquivo {}",
                path.display()
            );
            continue;
        };

        let mut saved_for_image = 0;
        for (index, border) in borders.iter().enumerate() {
            let Some((left, top, width, height)) =
                bbox_with_padding(border, image_width, image_height)
            else {
                continue;
            };

            let output_path = output_directory.join(format!("{stem}_objeto_{}.bmp", index + 1));
            match save_crop(&image, left, top, width, height, &output_path) {
                Ok(()) => {
                    crop_count += 1;
                    saved_for_image += 1;
                    println!("Recorte salvo: {}", output_path.display());
                }
                Err(error) => eprintln!("Falha ao salvar {}: {error}", output_path.display()),
            }
        }

        println!(
            "{}: {} objeto(s) recortado(s)",
            path.display(),
            saved_for_image
        );
    }

    println!(
        "Concluído: {} imagem(ns) BMP analisada(s), {} recorte(s) salvo(s) em {}",
        image_paths.len(),
        crop_count,
        output_directory.display()
    );
    Ok(())
}

fn save_crop(
    image: &DynamicImage,
    left: u32,
    top: u32,
    width: u32,
    height: u32,
    output_path: &Path,
) -> image::ImageResult<()> {
    image
        .crop_imm(left, top, width, height)
        .save_with_format(output_path, ImageFormat::Bmp)
}

struct LoadedImage {
    path: PathBuf,
    original: RgbaImage,
    displayed: RgbaImage,
    texture: Option<TextureHandle>,
    borders: Vec<Vec<(u32, u32)>>,
    current_obj: usize,
}

struct ImageBrowser {
    images: Vec<LoadedImage>,
    selected: usize,
    status: String,
    obj_info: String,
}

impl ImageBrowser {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            images: Vec::new(),
            selected: 0,
            status: "Nenhuma imagem carregada".to_owned(),
            obj_info: "".to_owned(),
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
                    loaded.push(LoadedImage {
                        path,
                        original: image.to_rgba8(),
                        displayed: image.to_rgba8(),
                        texture: None,
                        borders,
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
                "{} imagem(ns) carregada(s); falha ao abrir: {}",
                self.images.len(),
                errors.join("; ")
            )
        };
    }

    fn set_selected(&mut self, index: usize) {
        if index < self.images.len() {
            self.selected = index;
            self.set_obj(0);
        }
        self.reset_current();
    }

    fn set_obj(&mut self, obj: usize) {
        if let Some(image) = self.current_mut() {
            image.current_obj = obj;
            if !image.borders.is_empty() {
                let total_pixels = image.borders[obj].len();
                self.obj_info = format!(
                    "Objeto {}/{} ({} pixels)",
                    obj + 1,
                    image.borders.len(),
                    total_pixels
                );
            } else {
                self.obj_info = "Nenhum objeto detectado".to_owned();
            }
        } else {
            self.obj_info = "".to_owned();
        }
    }

    fn reset_current(&mut self) {
        if let Some(image) = self.current_mut() {
            image.displayed = image.original.clone();
            image.texture = None;
        }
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
            ui.label(&self.obj_info);
            ui.separator();

            if ui.button("Alternar Objeto").clicked() {
                let (_, selected_images) = self.images.split_at_mut(self.selected);
                let image = &mut selected_images[0];

                if !image.borders.is_empty() {
                    let new_obj = (image.current_obj + 1) % image.borders.len();
                    self.set_obj(new_obj);
                    self.reset_current();
                }
            }

            let (_, selected_images) = self.images.split_at_mut(self.selected);
            let image = &mut selected_images[0];

            if !image.borders.is_empty() {
                let borders = &image.borders[image.current_obj];
                for (x, y) in borders {
                    image
                        .displayed
                        .put_pixel(*x, *y, image::Rgba([255, 0, 0, 255]));
                }
            }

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
    let mut args = std::env::args_os();
    let program = args.next().unwrap_or_default();

    if let Some(directory) = args.next() {
        if directory == "--help" || directory == "-h" {
            println!(
                "Uso: {} <diretório-com-imagens-BMP>",
                Path::new(&program).display()
            );
            return Ok(());
        }
        if args.next().is_some() {
            return Err(format!(
                "Uso: {} <diretório-com-imagens-BMP>",
                Path::new(&program).display()
            )
            .into());
        }
        return process_directory(Path::new(&directory));
    }

    // eframe::run_native(
    //     "Navegador de imagens",
    //     eframe::NativeOptions::default(),
    //     Box::new(|cc| Ok(Box::new(ImageBrowser::new(cc)))),
    // )?;
    
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::bbox_with_padding;

    #[test]
    fn bbox_adds_padding_and_clamps_to_image_edges() {
        assert_eq!(
            bbox_with_padding(&[(11, 21), (20, 30)], 100, 100),
            Some((0, 10, 30, 30))
        );
        assert_eq!(
            bbox_with_padding(&[(98, 98)], 100, 100),
            Some((87, 87, 13, 13))
        );
    }

    #[test]
    fn bbox_is_absent_for_empty_border() {
        assert_eq!(bbox_with_padding(&[], 100, 100), None);
    }
}
