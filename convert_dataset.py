import pandas as pd

df = pd.read_csv("dataset.csv")

symptom_cols = [col for col in df.columns if col != "Disease"]

symptoms = set()
for col in symptom_cols:
    symptoms.update(df[col].dropna().unique())

symptoms = list(symptoms)

new_df = pd.DataFrame(columns=symptoms + ["Disease"])

for _, row in df.iterrows():
    row_dict = dict.fromkeys(symptoms, 0)

    for col in symptom_cols:
        val = row[col]
        if pd.notna(val):
            row_dict[val] = 1

    row_dict["Disease"] = row["Disease"]
    new_df.loc[len(new_df)] = row_dict

new_df.to_csv("final_dataset.csv", index=False)

print("✅ Done")