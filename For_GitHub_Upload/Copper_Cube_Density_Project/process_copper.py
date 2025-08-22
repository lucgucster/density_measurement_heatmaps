import os
import re
import glob
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

def find_specific_raw_data_file(base_path, sample_id):
    """
    Finds the specific CSV file for a given sample ID.

    Args:
        base_path (str): The root directory to start the search from.
        sample_id (str): The ID of the sample to find (e.g., 'CU_01').

    Returns:
        str or None: The path to the CSV file if found, otherwise None.
    """
    # Construct the expected path pattern for the sample's CSV file.
    # This looks for a CSV inside a folder with the exact sample_id name.
    search_pattern = os.path.join(base_path, sample_id, '*.csv')
    files = glob.glob(search_pattern)
    # Return the first file found, or None if the list is empty.
    return files[0] if files else None

def process_file(file_path):
    """
    Reads a single CSV file, extracts the value from the 13th row.

    Args:
        file_path (str): The path to the CSV file.

    Returns:
        float or None: The extracted area value, or None if processing fails.
    """
    try:
        with open(file_path, 'r', encoding='latin-1') as f:
            lines = f.readlines()
        
        if len(lines) >= 13:
            target_line = lines[12]
            parts = target_line.strip().split(',')
            if len(parts) > 1:
                raw_value = parts[1].strip().replace('"', '').replace('%', '')
                return float(raw_value)
        return None
    except (ValueError, IndexError, Exception):
        return None

def generate_heatmap(data_df, title, power_labels, scanspeed_labels):
    """
    Generates and displays a heatmap, handling missing data and dynamic text color.

    Args:
        data_df (pd.DataFrame): DataFrame with 16 samples, may contain NaN for area_value.
        title (str): The title for the heatmap.
        power_labels (list): List of power values for the Y-axis.
        scanspeed_labels (list): List of scan speed values for the X-axis.
    """
    if data_df.empty or len(data_df) != 16:
        print(f"❌ Skipping '{title}'. Expected 16 data points, but found {len(data_df)}.")
        return

    rows, cols = 4, 4
    
    # Reshape area values. Missing values will be NaN.
    heatmap_data = data_df['area_value'].values.reshape(rows, cols)
    
    # Set the color scale range
    vmin, vmax = 92, 100

    # Create annotations. If area_value is NaN, the annotation is 'X'.
    def create_annotation(row):
        if pd.isna(row['area_value']):
            return "X"
        else:
            return f"{row['sample_id']}\n{row['area_value']:.3f}"
            
    annot_data = data_df.apply(create_annotation, axis=1).values.reshape(rows, cols)

    plt.figure(figsize=(12, 8))
    ax = sns.heatmap(
        heatmap_data,
        annot=False, # Annotations will be added manually for color control
        fmt="",
        cmap="YlGnBu",
        linewidths=.5,
        linecolor='black',
        xticklabels=scanspeed_labels,
        yticklabels=power_labels,
        cbar_kws={'label': 'Density (%)'},
        vmin=vmin,
        vmax=vmax
    )

    # Add annotations with dynamic text color for readability
    # Calculate the threshold for switching text color (midpoint of the color scale)
    threshold = (vmax + vmin) / 2
    
    # Loop over the data and add text annotations
    for i in range(rows):
        for j in range(cols):
            cell_value = heatmap_data[i, j]
            # --- FIX: Reversed the text color logic ---
            text_color = "black" if cell_value < threshold else "white"
            # For missing values (NaN), also use black text for the 'X'
            if pd.isna(cell_value):
                text_color = "black"
            
            ax.text(j + 0.5, i + 0.5, annot_data[i, j],
                    ha='center', va='center', color=text_color, size=12)
    
    ax.set_title(title, fontsize=18, pad=20)
    ax.set_xlabel('Scan speed in mm/s', fontsize=12)
    ax.set_ylabel('Power in W', fontsize=12)
    
    plt.xticks(rotation=0) 
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.show()

def main():
    """
    Main function to orchestrate the data processing and heatmap generation.
    """
    base_data_path = "./Raw_Data"
    param_file_path = "./parameters_copper.csv"
    
    try:
        param_df = pd.read_csv(param_file_path)
    except FileNotFoundError:
        print(f"\n❌ Error: The parameters file '{param_file_path}' was not found.")
        return

    print(f"✅ Found parameters for {len(param_df)} samples in '{param_file_path}'.")
    print("\nStarting data processing...")

    processed_data = []
    # Loop through the parameters file to ensure all samples are accounted for.
    for index, row in tqdm(param_df.iterrows(), total=param_df.shape[0], desc="Processing samples"):
        raw_sample_id = row['SampleID'].strip()
        
        # --- FIX: Standardize sample ID to have a leading zero for numbers < 10 ---
        parts = raw_sample_id.split('_')
        if len(parts) == 2 and parts[1].isdigit():
            number = int(parts[1])
            # Format the number with zero-padding to two digits (e.g., 1 -> '01', 10 -> '10')
            formatted_number = f"{number:02d}"
            sample_id = f"{parts[0]}_{formatted_number}"
        else:
            # If the format is unexpected, use the raw ID
            sample_id = raw_sample_id
        # --- END FIX ---

        # Find the specific CSV file for this sample using the corrected ID.
        file_path = find_specific_raw_data_file(base_data_path, sample_id)
        
        area_value = None
        if file_path:
            # If a file was found, process it.
            area_value = process_file(file_path)
        
        # If file not found or failed processing, area_value remains None (will become NaN).
        processed_data.append({
            'sample_id': sample_id, # Use the corrected sample_id for the final dataframe
            'area_value': area_value if area_value is not None else np.nan
        })

    print("\n✅ Data processing complete.")
    
    data_df = pd.DataFrame(processed_data)
    
    # Merge with parameter data to get Power and Speed columns.
    # We need to use the corrected sample_id for merging, so we'll add it to param_df
    param_df['corrected_sample_id'] = data_df['sample_id']
    param_df.rename(columns={'SampleID': 'sample_id', 'Power': 'Laser Power [W]', 'Speed': 'Scan Speed [mm/s]'}, inplace=True)
    # Merge using the corrected ID
    merged_df = pd.merge(data_df, param_df.drop(columns=['sample_id']), left_on='sample_id', right_on='corrected_sample_id', how='left')


    # Sort the merged DataFrame by the numeric part of the sample ID.
    merged_df['numeric_id'] = merged_df['sample_id'].str.extract(r'(\d+)').astype(int)
    sorted_df = merged_df.sort_values(by='numeric_id').reset_index(drop=True)
    
    print("\nGenerating heatmaps...")
    
    # First heatmap: Samples 1-16
    df1 = sorted_df.iloc[0:16]
    power_labels_1 = sorted(df1['Laser Power [W]'].unique())
    scanspeed_labels_1 = sorted(df1['Scan Speed [mm/s]'].unique())
    generate_heatmap(df1, 'Copper - processing parameters using mode 6 (ring beam)', power_labels_1, scanspeed_labels_1)

    # Second heatmap: Samples 17-32
    df2 = sorted_df.iloc[16:32]
    power_labels_2 = sorted(df2['Laser Power [W]'].unique())
    scanspeed_labels_2 = sorted(df2['Scan Speed [mm/s]'].unique())
    generate_heatmap(df2, 'Copper - processing parameters using mode 3', power_labels_2, scanspeed_labels_2)

    # Third heatmap: Samples 33-48
    df3 = sorted_df.iloc[32:48]
    power_labels_3 = sorted(df3['Laser Power [W]'].unique())
    scanspeed_labels_3 = sorted(df3['Scan Speed [mm/s]'].unique())
    generate_heatmap(df3, 'Copper - processing parameters using mode 0 (gaussian beam)', power_labels_3, scanspeed_labels_3)

if __name__ == "__main__":
    main()
