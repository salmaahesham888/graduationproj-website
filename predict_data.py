import pandas as pd
import joblib

print("Loading model and column structure...")
try:
    model = joblib.load("attrition_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    print("Model and columns loaded successfully.")
except FileNotFoundError:
    print("Error: Model files not found.")
    exit()

new_data_file = "AEA_Cleaned.csv"
print(f"Reading input data from '{new_data_file}'...")
new_data = pd.read_csv(new_data_file)
original_data_with_results = new_data.copy()

print("Processing input data...")
processed_data = pd.get_dummies(new_data)
processed_data = processed_data.reindex(columns=model_columns, fill_value=0)
print("Data formatted successfully.")

print("Running predictions...")
predictions = model.predict(processed_data)
print("Predictions complete.")

original_data_with_results['Attrition_Prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
output_filename = "Final_Prediction_Results.csv"
original_data_with_results.to_csv(output_filename, index=False)

print("\n--- Process Complete ---")
print(f"Results saved to: {output_filename}")
