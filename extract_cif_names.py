import pandas as pd

def extract_cif_names(input_file, output_file):
    try:
        # Read the tsv file using tab as the separator
        df = pd.read_csv(input_file, sep='\t')
        
        # Check if the 'pdb' column exists in the file
        if 'pdb' in df.columns:
            # Extract unique PDB IDs to avoid duplicates
            unique_pdb_ids = df['pdb'].unique().tolist()
            
            # Format IDs as a comma-separated string
            output_content = ",".join(map(str, unique_pdb_ids))
            
            # Write the formatted string to the output text file
            with open(output_file, 'w') as f:
                f.write(output_content)
            
            print(f"Successfully extracted {len(unique_pdb_ids)} unique CIF names to {output_file}")
        else:
            print(f"Error: Column 'pdb' not found in {input_file}.")
            
    except Exception as e:
        print(f"An error occurred while processing the file: {e}")

# Execute the extraction process
extract_cif_names('small_summary.tsv', 'cifList.txt')