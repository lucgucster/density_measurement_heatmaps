import os
import re
import glob
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

def find_raw_data_files(base_path):
    """
    Recursively finds all CSV files in the specified base path.

    Args:
        base_path (str): The root directory to start the search from.

    Returns:
        list: A list of paths to all found CSV files.
    """
    # Use glob to find all CSV files recursively.
    return glob.glob(os.path.join(base_path, '**', '*.csv'), recursive=True)

def process_file(file_path):
    """
    Reads a single CSV file, extracts the value from the 13th row.

    Args:
        file_path (str): The path to the CSV file.

    Returns:
        tuple: A tuple containing the sample ID and the extracted value,
               or (None, None) if processing fails.
    """
    try:
        # Open the file and read it line by line. We specify the 'latin-1' encoding
        # to handle special characters (like the micro symbol) that can cause a UnicodeDecodeError.
        with open(file_path, 'r', encoding='latin-1') as f:
            lines = f.readlines()

        # The desired value is on the 13th line (index 12).
        if len(lines) >= 13:
            target_line = lines[12]
            parts = target_line.strip().split(',')
            
            if len(parts) > 1:
                # The value is the second element (index 1) of the split line.
                raw_value = parts[1].strip().replace('"', '')
                # Fix: Remove the '%' character before converting to float.
                raw_value = raw_value.replace('%', '')
                area_value = float(raw_value)
                
                # Extract the sample ID from the file path
                sample_id = os.path.basename(os.path.dirname(file_path))
                
                return sample_id, area_value
            else:
                # This case is now less likely to happen with the correct index, but good to keep.
                return None, None
        else:
            return None, None
    except (ValueError, IndexError):
        # Fail silently during processing to not clutter the progress bar
        return None, None
    except Exception:
        return None, None

def generate_heatmap(data_df, title, power_labels, scanspeed_labels):
    """
    Generates and displays a heatmap from the processed porosity data.

    Args:
        data_df (pd.DataFrame): The DataFrame containing 16 samples with 'sample_id', 'area_value', etc.
        title (str): The title for the heatmap.
        power_labels (list): List of power values for the Y-axis.
        scanspeed_labels (list): List of scan speed values for the X-axis.
    """
    if data_df.empty or len(data_df) != 16:
        print(f"❌ Skipping '{title}'. Expected 16 data points, but found {len(data_df)}.")
        return

    # The grid for each heatmap is 4x4.
    rows = 4
    cols = 4
    
    # Reshape the 'area_value' series into a 4x4 numpy array.
    heatmap_data = data_df['area_value'].values.reshape(rows, cols)
    
    # Create a separate numpy array for the annotations, combining sample ID and value.
    annot_data = data_df.apply(lambda row: f"{row['sample_id']}\n{row['area_value']:.3f}", axis=1).values.reshape(rows, cols)

    # Set the color scale range
    vmin, vmax = 98, 100

    plt.figure(figsize=(12, 8)) # Increased figure size for better spacing
    ax = sns.heatmap(
        heatmap_data,
        annot=False, # Annotations will be added manually for color control
        fmt="",      # Use an empty format string since we are providing pre-formatted text annotations
        cmap="YlGnBu", # Changed the colormap for a different aesthetic
        linewidths=.5,
        linecolor='black',
        xticklabels=scanspeed_labels,
        yticklabels=power_labels,
        cbar_kws={'label': 'Density (%)'}, # Added a label to the color bar
        vmin=vmin,  # Set the minimum value for the color scale
        vmax=vmax   # Set the maximum value for the color scale
    )

    # Add annotations with dynamic text color for readability
    # Calculate the threshold for switching text color (midpoint of the color scale)
    threshold = (vmax + vmin) / 2
    
    # Loop over the data and add text annotations
    for i in range(rows):
        for j in range(cols):
            cell_value = heatmap_data[i, j]
            text_color = "black" if cell_value < threshold else "white"
            
            ax.text(j + 0.5, i + 0.5, annot_data[i, j],
                    ha='center', va='center', color=text_color, size=12)
    
    ax.set_title(title, fontsize=18, pad=20) # Increased font size and padding
    ax.set_xlabel('Scan speed in mm/s', fontsize=12)
    ax.set_ylabel('Power in W', fontsize=12)
    
    # Ensure labels are not rotated
    plt.xticks(rotation=0) 
    plt.yticks(rotation=0)

    # Adjust layout to prevent labels from being cut off
    plt.tight_layout()

    # Show the plot instead of saving it
    plt.show()

def main():
    """
    Main function to orchestrate the data processing and heatmap generation.
    """
    # Corrected paths to be relative to the script's location
    base_data_path = "./Raw_Data"
    param_file_path = "./parameters_inconel.csv"
    
    print("Searching for raw data files...")
    raw_files = find_raw_data_files(base_data_path)
    
    if not raw_files:
        print("❌ No raw data files found. Please check your path.")
        return

    print(f"\n✅ Found {len(raw_files)} total data files for processing.")
    print("\nStarting data processing...")

    processed_data = []
    for file_path in tqdm(raw_files, desc="Processing files"):
        sample_id, area_value = process_file(file_path)
        if sample_id and area_value is not None:
            processed_data.append({
                'sample_id': sample_id,
                'area_value': area_value
            })

    if len(processed_data) != 48:
        print(f"\n❌ WARNING: Expected 48 valid data points but only found {len(processed_data)}.")
        print("Cannot generate all heatmaps.")
        return

    print("\n✅ Data processing complete.")
    
    # Convert the list of dictionaries to a pandas DataFrame
    data_df = pd.DataFrame(processed_data)
    
    # --- Load and merge parameters data ---
    try:
        param_df = pd.read_csv(param_file_path)
        # Corrected column mapping to match the provided CSV file
        param_df.rename(columns={'SampleID': 'sample_id', 'Power': 'Laser Power [W]', 'Speed': 'Scan Speed [mm/s]'}, inplace=True)
        # Ensure sample_id column is clean for merging
        param_df['sample_id'] = param_df['sample_id'].str.strip()
        
        # Merge the porosity data with the parameters data
        merged_df = pd.merge(data_df, param_df, on='sample_id', how='left')
        
        if merged_df['Laser Power [W]'].isnull().any():
            print("\n❌ WARNING: Some samples could not be matched with parameters from the CSV file.")
            print("Please check for inconsistencies in sample IDs between your folders and the CSV.")
            return

    except FileNotFoundError:
        print(f"\n❌ Error: The parameters file '{param_file_path}' was not found.")
        print("Please ensure the file exists and the path is correct.")
        return

    # Sort the merged DataFrame by the numeric part of the sample ID to ensure correct ordering
    merged_df['numeric_id'] = merged_df['sample_id'].str.extract(r'(\d+)').astype(int)
    sorted_df = merged_df.sort_values(by='numeric_id').reset_index(drop=True)
    
    # --- SPLIT DATA AND GENERATE HEATMAPS ---
    print("\nGenerating heatmaps...")
    
    # First heatmap: Samples 1-16 (Now correctly labeled as Mode 6)
    df1 = sorted_df.iloc[0:16]
    power_labels_1 = sorted(df1['Laser Power [W]'].unique())
    scanspeed_labels_1 = sorted(df1['Scan Speed [mm/s]'].unique())
    generate_heatmap(df1, 'processing parameters using mode 6 (ring beam)', power_labels_1, scanspeed_labels_1)

    # Second heatmap: Samples 17-32
    df2 = sorted_df.iloc[16:32]
    power_labels_2 = sorted(df2['Laser Power [W]'].unique())
    scanspeed_labels_2 = sorted(df2['Scan Speed [mm/s]'].unique())
    generate_heatmap(df2, 'processing parameters using mode 3', power_labels_2, scanspeed_labels_2)

    # Third heatmap: Samples 33-48 (Now correctly labeled as Mode 0)
    df3 = sorted_df.iloc[32:48]
    power_labels_3 = sorted(df3['Laser Power [W]'].unique())
    scanspeed_labels_3 = sorted(df3['Scan Speed [mm/s]'].unique())
    generate_heatmap(df3, 'processing parameters using mode 0 (gaussian beam)', power_labels_3, scanspeed_labels_3)

if __name__ == "__main__":
    main()
