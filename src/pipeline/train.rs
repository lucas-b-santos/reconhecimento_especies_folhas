use anyhow::{ Result, anyhow};
use csv::{ReaderBuilder, WriterBuilder};
use serde::{Serialize};
use smartcore::ensemble::random_forest_classifier::{
    RandomForestClassifier, RandomForestClassifierParameters,
};
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::metrics::accuracy;
use std::collections::{BTreeMap, HashMap};
use std::fs::{File};
use std::path::{Path};

pub const FEATURE_COLUMNS: [&str; 10] = [
    "compactness",
    "circularity",
    "eccentricity",
    "rectangularity",
    "radial_cv",
    "mean_r_norm",
    "mean_g_norm",
    "mean_b_norm",
    "std_luma",
    "std_r_norm",
];

pub const CLASS_NAMES: [&str; 6] = [
    "folhado",
    "araca",
    "quaresmeira",
    "pessegueiro",
    "coleus",
    "uva_do_mato",
];


const EMBEDDED_CSV: &str = include_str!("./consolidated.csv");

#[derive(Debug, Clone)]
pub struct SampleRow {
    pub features: Vec<f64>,
    pub class_name: String,
    pub class_id: u32,
}

#[derive(Debug, Clone)]
pub struct StandardScaler {
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
}

impl StandardScaler {
    /// Ajusta media e desvio padrao apenas sobre os dados de TREINO.
    pub fn fit(x_train: &[Vec<f64>]) -> Result<Self> {
        let n_samples = x_train.len();
        if n_samples == 0 {
            return Err(anyhow!("Conjunto de treino vazio para o StandardScaler"));
        }
        let n_features = x_train[0].len();
        let mut means = vec![0.0; n_features];
        let mut stds = vec![1.0; n_features];

        for row in x_train {
            if row.len() != n_features {
                return Err(anyhow!("Numero inconsistente de features entre linhas"));
            }
            for (j, &val) in row.iter().enumerate() {
                means[j] += val;
            }
        }
        for m in &mut means {
            *m /= n_samples as f64;
        }

        for j in 0..n_features {
            let var = x_train
                .iter()
                .map(|row| {
                    let diff = row[j] - means[j];
                    diff * diff
                })
                .sum::<f64>()
                / (n_samples as f64);
            let sd = var.sqrt();
            stds[j] = if sd > 1e-12 { sd } else { 1.0 };
        }

        Ok(Self { means, stds })
    }

    pub fn transform(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(x.len());
        for row in x {
            if row.len() != self.means.len() {
                return Err(anyhow!("Dimensao de feature incompativel com o scaler"));
            }
            let scaled: Vec<f64> = row
                .iter()
                .enumerate()
                .map(|(j, &val)| (val - self.means[j]) / self.stds[j])
                .collect();
            out.push(scaled);
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct ConfusionMatrix6 {
    /// `matrix[real][predito]`
    pub matrix: [[usize; 6]; 6],
    pub total_samples: usize,
    pub total_correct: usize,
}

impl ConfusionMatrix6 {
    pub fn new() -> Self {
        Self {
            matrix: [[0; 6]; 6],
            total_samples: 0,
            total_correct: 0,
        }
    }

    pub fn record(&mut self, actual: usize, predicted: usize) -> Result<()> {
        if actual >= 6 || predicted >= 6 {
            return Err(anyhow!(
                "Indice de classe fora do intervalo 0..5: real={}, predito={}",
                actual,
                predicted
            ));
        }
        self.matrix[actual][predicted] += 1;
        self.total_samples += 1;
        if actual == predicted {
            self.total_correct += 1;
        }
        Ok(())
    }

    pub fn accuracy(&self) -> f64 {
        if self.total_samples == 0 {
            0.0
        } else {
            (self.total_correct as f64) / (self.total_samples as f64)
        }
    }

    /// Imprime a matriz de confusao formatada no terminal + metricas por classe.
    pub fn print_report(&self) {
        println!("\n=== MATRIZ DE CONFUSAO (Linhas = Real | Colunas = Predito) ===");
        print!("{:<14}", "Real \\ Pred");
        for &name in &CLASS_NAMES {
            print!("{:>13}", name);
        }
        println!("{:>10}", "Total");

        for (r, &real_name) in CLASS_NAMES.iter().enumerate() {
            print!("{:<14}", real_name);
            let mut row_sum = 0usize;
            for c in 0..6 {
                let val = self.matrix[r][c];
                row_sum += val;
                print!("{:>13}", val);
            }
            println!("{:>10}", row_sum);
        }

        println!(
            "\nAcuracia global: {:.2}% ({}/{})",
            self.accuracy() * 100.0,
            self.total_correct,
            self.total_samples
        );

        println!("\n=== METRICAS POR ESPECIE ===");
        println!(
            "{:<14} {:>10} {:>10} {:>10} {:>8}",
            "Especie", "Precisao", "Recall", "F1-Score", "Suporte"
        );

        for c in 0..6 {
            let tp = self.matrix[c][c] as f64;
            let fp: f64 = (0..6)
                .filter(|&r| r != c)
                .map(|r| self.matrix[r][c])
                .sum::<usize>() as f64;
            let fn_val: f64 = (0..6)
                .filter(|&col| col != c)
                .map(|col| self.matrix[c][col])
                .sum::<usize>() as f64;
            let support: usize = (0..6).map(|col| self.matrix[c][col]).sum();

            let precision = if tp + fp > 0.0 { tp / (tp + fp) } else { 0.0 };
            let recall = if tp + fn_val > 0.0 {
                tp / (tp + fn_val)
            } else {
                0.0
            };
            let f1 = if precision + recall > 0.0 {
                2.0 * precision * recall / (precision + recall)
            } else {
                0.0
            };

            println!(
                "{:<14} {:>9.2}% {:>9.2}% {:>9.2}% {:>8}",
                CLASS_NAMES[c],
                precision * 100.0,
                recall * 100.0,
                f1 * 100.0,
                support
            );
        }
    }

    /// Exporta a matriz de confusao para CSV para facilitar tabelas ou graficos no relatorio.
    pub fn save_csv(&self, path: &Path) -> Result<()> {
        #[derive(Serialize)]
        struct CmRow<'a> {
            real: &'a str,
            folhado: usize,
            araca: usize,
            quaresmeira: usize,
            pessegueiro: usize,
            coleus: usize,
            uva_do_mato: usize,
        }

        let file = File::create(path)?;
        let mut wtr = WriterBuilder::new().has_headers(true).from_writer(file);

        for (r, &real_name) in CLASS_NAMES.iter().enumerate() {
            wtr.serialize(CmRow {
                real: real_name,
                folhado: self.matrix[r][0],
                araca: self.matrix[r][1],
                quaresmeira: self.matrix[r][2],
                pessegueiro: self.matrix[r][3],
                coleus: self.matrix[r][4],
                uva_do_mato: self.matrix[r][5],
            })?;
        }
        wtr.flush()?;
        Ok(())
    }
}

fn parse_class_name(raw_label: &str) -> Result<(String, u32)> {
    let normalized = raw_label.trim().to_ascii_lowercase();
    CLASS_NAMES
        .iter()
        .position(|&c| c == normalized)
        .map(|idx| (normalized, idx as u32))
        .ok_or_else(|| anyhow!("Label desconhecido: '{}'", raw_label))
}

fn load_consolidated_csv() -> Result<(Vec<Vec<f64>>, Vec<u32>)> {
    let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(EMBEDDED_CSV.as_bytes());
    let headers = rdr.headers()?.clone();
    let mut col_index: HashMap<String, usize> = HashMap::new();
    for (i, h) in headers.iter().enumerate() {
        col_index.insert(h.trim().to_string(), i);
    }

    let mut x_rows = Vec::new();
    let mut y_ids = Vec::new();

    for record_res in rdr.records() {
        let record = record_res?;
        let mut feats = Vec::with_capacity(FEATURE_COLUMNS.len());
        for col in FEATURE_COLUMNS {
            let val: f64 = record[col_index[col]].trim().parse()?;
            feats.push(val);
        }

        let (_, class_id) = parse_class_name(&record[col_index["label"]])?;
        x_rows.push(feats);
        y_ids.push(class_id);
    }

    Ok((x_rows, y_ids))
}

fn to_dense_matrix(rows: &[Vec<f64>]) -> Result<DenseMatrix<f64>> {
    if rows.is_empty() {
        return Err(anyhow!("Matriz vazia"));
    }
    let n_cols = rows[0].len();
    for r in rows {
        if r.len() != n_cols {
            return Err(anyhow!("Linhas com quantidade diferente de colunas"));
        }
    }
    DenseMatrix::from_2d_vec(&rows.to_vec())
        .map_err(|e| anyhow!("Erro ao criar DenseMatrix: {:?}", e))
}

fn train_and_evaluate_rf(
    x_rows: &[Vec<f64>],
    y_ids: &[u32],
    k_folds: usize,
) -> Result<(
    RandomForestClassifier<f64, u32, DenseMatrix<f64>, Vec<u32>>,
    StandardScaler,
)> {
    let n = x_rows.len();
    if n < k_folds || k_folds < 2 {
        return Err(anyhow!(
            "Numero de amostras insuficiente para {}-fold",
            k_folds
        ));
    }

    let mut by_class: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, &lbl) in y_ids.iter().enumerate() {
        by_class.entry(lbl).or_default().push(idx);
    }

    let mut fold_assignments = vec![0usize; n];
    for (_lbl, indices) in &by_class {
        for (pos, &sample_idx) in indices.iter().enumerate() {
            fold_assignments[sample_idx] = pos % k_folds;
        }
    }

    let rf_params = RandomForestClassifierParameters::default()
        .with_n_trees(100)
        .with_max_depth(8)
        .with_min_samples_leaf(1)
        .with_seed(42);

    let mut total_correct = 0usize;
    let mut total_evaluated = 0usize;

    let mut cm = ConfusionMatrix6::new();

    for fold in 0..k_folds {
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        let mut test_x = Vec::new();
        let mut test_y = Vec::new();

        for i in 0..n {
            if fold_assignments[i] == fold {
                test_x.push(x_rows[i].clone());
                test_y.push(y_ids[i]);
            } else {
                train_x.push(x_rows[i].clone());
                train_y.push(y_ids[i]);
            }
        }

        if test_x.is_empty() || train_x.is_empty() {
            continue;
        }

        let scaler = StandardScaler::fit(&train_x)?;
        let train_x_scaled = scaler.transform(&train_x)?;
        let test_x_scaled = scaler.transform(&test_x)?;

        let x_tr_mat = to_dense_matrix(&train_x_scaled)?;
        let x_te_mat = to_dense_matrix(&test_x_scaled)?;

        let model = RandomForestClassifier::fit(&x_tr_mat, &train_y, rf_params.clone())
            .map_err(|e| anyhow!("Falha no treino do Random Forest: {:?}", e))?;

        let preds = model
            .predict(&x_te_mat)
            .map_err(|e| anyhow!("Falha na predicao do Random Forest: {:?}", e))?;

        let acc = accuracy(&test_y, &preds);
        for (pred, &actual) in preds.iter().zip(test_y.iter()) {
            if *pred == actual {
                total_correct += 1;
            }
            total_evaluated += 1;
        }

        println!(
            "Fold {}/{} -> amostras teste: {} | acuracia: {:.2}%",
            fold + 1,
            k_folds,
            test_y.len(),
            acc * 100.0
        );

        for (pred, &actual) in preds.iter().zip(test_y.iter()) {
            cm.record(actual as usize, *pred as usize)?;
        }
    }

    let mean_acc = if total_evaluated > 0 {
        (total_correct as f64) / (total_evaluated as f64)
    } else {
        0.0
    };
    println!(
        "Acuracia media ({}-fold estratificado): {:.2}% ({}/{})",
        k_folds,
        mean_acc * 100.0,
        total_correct,
        total_evaluated
    );

    cm.print_report();

    let final_scaler = StandardScaler::fit(x_rows)?;
    let x_all_scaled = final_scaler.transform(x_rows)?;
    let x_all_mat = to_dense_matrix(&x_all_scaled)?;

    let final_model = RandomForestClassifier::fit(&x_all_mat, &y_ids.to_vec(), rf_params)
        .map_err(|e| anyhow!("Falha no treino do modelo final: {:?}", e))?;

    Ok((final_model, final_scaler))
}



/// Inferencia de uma nova amostra retornando o nome da classe em `CLASS_NAMES`.
pub fn predict_sample<'a>(
    model: &RandomForestClassifier<f64, u32, DenseMatrix<f64>, Vec<u32>>,
    scaler: &StandardScaler,
    features: &[f64],
) -> Result<&'a str> {
    if features.len() != FEATURE_COLUMNS.len() {
        return Err(anyhow!(
            "Esperadas {} features, recebidas {}",
            FEATURE_COLUMNS.len(),
            features.len()
        ));
    }

    let scaled = scaler.transform(&[features.to_vec()])?;
    let mat = to_dense_matrix(&scaled)?;
    let preds = model
        .predict(&mat)
        .map_err(|e| anyhow!("Erro na inferencia: {:?}", e))?;

    let id = preds[0] as usize;
    CLASS_NAMES
        .get(id)
        .copied()
        .ok_or_else(|| anyhow!("Indice de classe fora do intervalo: {}", id))
}

pub fn train_model() -> Result<(RandomForestClassifier<f64, u32, DenseMatrix<f64>, Vec<u32>>, StandardScaler)> {
    
    let (x_rows, y_labels) = load_consolidated_csv()?;

    // 3. Treina e avalia o ensemble (com 6-fold ou min(6, n))
    let k = 6usize.min(x_rows.len());
    let (model, scaler) = train_and_evaluate_rf(&x_rows, &y_labels, k)?;

    Ok((model, scaler))
}
