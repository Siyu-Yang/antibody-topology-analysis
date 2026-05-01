import os
import subprocess
import pandas as pd
import numpy as np
import gemmi
import networkx as nx
from scipy.spatial import KDTree
from anarci import anarci
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, monotonically_increasing_id

# --- Configuration & Mapping ---
RESIDUE_MAPPING = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'XAA': 'X'
}
# IMGT CDR definitions
CDR_DEFS = {'CDR1': (27, 38), 'CDR2': (56, 65), 'CDR3': (105, 117)}

def get_clean_sequence(residues):
    """Convert gemmi residues to a single-letter AA string for ANARCI."""
    return "".join([RESIDUE_MAPPING.get(r.name.upper(), 'X') for r in residues])

def extract_atoms_with_labels(structure, h_id, l_id, target_mode='all_cdr'):
    """
    Extract atom coordinates and labels based on the target mode.
    FIXED: target_mode logic to align with Task loops.
    """
    heavy_elements = {'C', 'N', 'O', 'S'}
    coords, labels, metadata = [], [], []
    
    chains = [c for c in [h_id, l_id] if isinstance(c, str) and c.lower() != "nan"]
    for c_id in set(chains):
        if c_id not in [c.name for c in structure[0]]: continue
        chain = structure[0][c_id]
        residues = [r for r in chain if r.name.upper() in RESIDUE_MAPPING]
        seq = get_clean_sequence(residues)
        
        # Run ANARCI to get IMGT numbering
        results = anarci([("id", seq)], scheme="imgt", output=False)
        if not results[0] or not results[0][0]: continue

        for d_idx, domain_info in enumerate(results[0][0]):
            numbering, start_ptr = domain_info[0], domain_info[1]
            domain_type = results[1][0][d_idx]['chain_type'] 
            
            curr_res_ptr = start_ptr
            for (pos_tuple, aa) in numbering:
                if aa == '-': continue
                imgt_idx = pos_tuple[0]
                
                is_h3 = (domain_type == 'H' and 105 <= imgt_idx <= 117)
                is_any_cdr = any(s <= imgt_idx <= e for s, e in CDR_DEFS.values())
                
                keep = False
                atom_label = 'other'
                
                # FIXED: Added 'cdr' to the allowed target_mode for task 1
                if target_mode in ['all_cdr', 'cdr'] and is_any_cdr:
                    keep = True
                    atom_label = 'cdrh3' if is_h3 else 'other_cdr'
                elif target_mode == 'fr' and not is_any_cdr:
                    keep = True
                    atom_label = 'fr'
                elif target_mode == 'cdrh3_only' and is_h3:
                    keep = True
                    atom_label = 'cdrh3'

                if keep and curr_res_ptr < len(residues):
                    res = residues[curr_res_ptr]
                    for atom in res:
                        if atom.element.name in heavy_elements:
                            coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                            labels.append(atom_label)
                            metadata.append((c_id, curr_res_ptr))
                curr_res_ptr += 1
    return coords, labels, metadata

def build_graph_save(coords, metadata, out_path, cutoff=6.0, naa=2):
    """Construct PSN and save in ORCA format."""
    if not coords or len(coords) < 4: return False
    coords_np = np.array(coords)
    tree = KDTree(coords_np)
    pairs = tree.query_pairs(r=cutoff)
    G = nx.Graph()
    G.add_nodes_from(range(len(coords)))
    for i, j in pairs:
        c1, r1 = metadata[i]
        c2, r2 = metadata[j]
        if c1 == c2:
            if abs(r1 - r2) >= naa: G.add_edge(i, j)
        else:
            G.add_edge(i, j)
    
    if G.number_of_edges() == 0: return False

    with open(out_path, 'w') as f:
        f.write(f"{G.number_of_nodes()} {G.number_of_edges()}\n")
        for u, v in G.edges(): f.write(f"{u} {v}\n")
    return True

# --- Spark Worker Function ---
def process_partition(rows):
    CIF_DIR = os.path.abspath("./dataset/cif/")
    ORCA_BIN = os.path.abspath("./orca")
    OUT_DIR = os.path.abspath("./output_results_new/")
    os.makedirs(f"{OUT_DIR}/gdvm", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/nets", exist_ok=True)
    
    results = []
    for row in rows:
        pdb, h_id, l_id, idx = row.pdb, row.Hchain, row.Lchain, row.row_index
        c_path = os.path.join(CIF_DIR, f"{pdb}.cif")
        
        try:
            doc = gemmi.cif.read_file(c_path)
            struct = gemmi.make_structure_from_block(doc.sole_block())
            
            # --- TASK 1: Global Paratope vs Framework (naa=5) ---
            for m, n_val in [('cdr', 5), ('fr', 5)]:
                c, l, meta = extract_atoms_with_labels(struct, h_id, l_id, target_mode=m)
                n_path = f"{OUT_DIR}/nets/{pdb}_{idx}_{m}_n5.txt"
                g_path = f"{OUT_DIR}/gdvm/{pdb}_{idx}_{m}_n5.txt"
                if build_graph_save(c, meta, n_path, naa=n_val):
                    subprocess.run([ORCA_BIN, "node", "4", n_path, g_path], check=True, capture_output=True)
                    g_df = pd.read_csv(g_path, sep=r'\s+', header=None)
                    results.append((pdb, f"{m}_global", g_df.sum().tolist()))

            # --- TASK 2: Integrated CDR Network (naa=2) ---
            # Used for: H3_with_context vs Local Background
            c, l, meta = extract_atoms_with_labels(struct, h_id, l_id, target_mode='all_cdr')
            n_path = f"{OUT_DIR}/nets/{pdb}_{idx}_cdr_integrated_n2.txt"
            g_path = f"{OUT_DIR}/gdvm/{pdb}_{idx}_cdr_integrated_n2.txt"
            
            if build_graph_save(c, meta, n_path, naa=2):
                subprocess.run([ORCA_BIN, "node", "4", n_path, g_path], check=True, capture_output=True)
                g_df = pd.read_csv(g_path, sep=r'\s+', header=None)
                g_df['label'] = l 
                
                # Slicing CDRH3 out of the integrated paratope
                h3_ctx = g_df[g_df['label'] == 'cdrh3'].drop(columns='label').sum().tolist()
                results.append((pdb, "cdrh3_with_context", h3_ctx))
                
                # Total paratope background
                cdr_bg = g_df.drop(columns='label').sum().tolist()
                results.append((pdb, "cdr_local_background", cdr_bg))

            # --- TASK 3: Isolated CDRH3 (naa=2) ---
            # Used for: Induced-fit analysis (Context vs No-context)
            c_iso, l_iso, meta_iso = extract_atoms_with_labels(struct, h_id, l_id, target_mode='cdrh3_only')
            n_path_iso = f"{OUT_DIR}/nets/{pdb}_{idx}_cdrh3_isolated_n2.txt"
            g_path_iso = f"{OUT_DIR}/gdvm/{pdb}_{idx}_cdrh3_isolated_n2.txt"
            
            if build_graph_save(c_iso, meta_iso, n_path_iso, naa=2):
                subprocess.run([ORCA_BIN, "node", "4", n_path_iso, g_path_iso], check=True, capture_output=True)
                g_df_iso = pd.read_csv(g_path_iso, sep=r'\s+', header=None)
                results.append((pdb, "cdrh3_no_context", g_df_iso.sum().tolist()))

        except Exception: continue
    return results

if __name__ == "__main__":
    spark = SparkSession.builder.appName("AntibodyMultiScaleAnalysis").master("local[8]").getOrCreate()
    sc = spark.sparkContext
    
    metadata_df = spark.read.option("header", "true").option("sep", "\t").csv("./dataset/small_summary.tsv")
    metadata_df = metadata_df.withColumn("row_index", monotonically_increasing_id()).repartition(8)

    rdd_results = metadata_df.rdd.mapPartitions(process_partition)
    all_data = rdd_results.collect()
    
    final_df = pd.DataFrame(all_data, columns=['pdb_id', 'label', 'gfv_vector'])
    target_labels = ['cdr_global', 'fr_global', 'cdrh3_with_context', 'cdrh3_no_context', 'cdr_local_background']
    
    # Save master CSVs for your local statistical/plotting script
    for label in target_labels:
        subset = final_df[final_df['label'] == label]
        if not subset.empty:
            subset.to_csv(f"master_gfv_{label}.csv", index=False)
            
            # # Print a quick summary for verification
            # vecs = np.array(subset['gfv_vector'].tolist())
            # sum_vec = np.sum(vecs, axis=0)
            # rel_gfv = sum_vec / np.sum(sum_vec)
            # print(f"Label: {label} | Total Samples: {len(subset)} | Top Orbit: Orbit {np.argmax(rel_gfv)}")

    spark.stop()