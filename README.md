# Stroke Triage Explainability (StrokeTriageNet)

This repository contains the implementation of `StrokeTriageNet`, a neural network designed to predict stroke occurrences, along with a comprehensive suite of explainable AI (XAI) techniques to interpret its predictions.

The primary goal of this project is not only to build an accurate predictive model but also to provide transparency into its decision-making process using state-of-the-art attribution methods, making it suitable and trustworthy for potential clinical deployment.

## Explainability Methods Implemented
To understand the feature attributions and the reasoning behind the model's predictions, the following techniques were implemented and evaluated:
- **LIME (Local Interpretable Model-agnostic Explanations):** Used for local surrogate modeling to explain individual predictions.
- **SHAP (SHapley Additive exPlanations):** Employed for theoretically sound feature attributions based on cooperative game theory.
- **Integrated Gradients (IG):** An axiomatic attribution method for neural networks that attributes the prediction to its baseline inputs.

## Repository Structure

- `stroketriagenet-assignment.ipynb`: The main Jupyter Notebook containing the entire pipeline (data preprocessing, model training, evaluation, and explainability implementations).
- `stroke_triage.csv`: The dataset used for training and evaluating the model.
- `stroke_triage_net.pth`: PyTorch model weights of the trained `StrokeTriageNet`.
- `loss_curve.png`: Visualization of the training and validation loss over epochs.
- `*_results.json`: JSON files (`lime_results.json`, `shap_results.json`, `ig_results.json`) containing the feature attribution scores for selected patients.
- `comparison_patient0.png`: Visual comparison of LIME, SHAP, and IG attributions for a specific patient.

## Setup and Installation

1. Clone this repository.
2. Ensure you have Python installed along with Jupyter Notebook or JupyterLab.
3. Install the required dependencies:
   ```bash
   pip install torch pandas numpy matplotlib scikit-learn lime shap captum
   ```

## Usage

1. Open `stroketriagenet-assignment.ipynb` in a Jupyter environment.
2. Run the cells sequentially to observe data loading, model training, and the generation of explanations.
3. The notebook will automatically generate and save the required `.json` and `.png` outputs in the root directory.

## Results & Clinical Recommendation
The notebook concludes with a detailed evaluation of each explainability technique and provides a recommendation on which method is most suitable for clinical integration based on robustness, clarity, and theoretical grounding.
