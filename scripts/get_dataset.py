import os
import sys
import shutil
import subprocess
import pandas as pd
from pathlib import Path



def run_bash_script(script_path, logger, script_task="download"):
    """Run the bash script and steam the output"""
    
    script = Path(script_path)
    if not script.exists():
        logger.error(f"Script not found: {script_path}")
        sys.exit(1)

    logger.info(f"Running {script_task} script")
    
    # Run the download script and unzip file
    process = subprocess.Popen(
        ["bash", str(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1
    )

    for line in process.stdout:
        clean = line.strip()

        if clean.startswith("[INFO]"):
            logger.info(clean)

    process.wait()

    if process.returncode == 0:
        logger.info(f"{script_task} script executed successfully")
    else:
        logger.error(f"{script_task} script failed with return code: {process.returncode}")
        sys.exit(process.returncode)



def create_proteome_id_species_name_map(stat_file, logger):
    """Cleanup the STAT file and fill in missing values"""

    dir_name = os.path.dirname(stat_file)
    stats = pd.read_csv(stat_file, skiprows=15, sep="\t")
    stats = stats[["Proteome_ID", "Tax_ID", "Species_Name"]]

    # Cleaning problematic lines
    stats.loc[
        (stats["Proteome_ID"] == "UP000000437") & (stats["Species_Name"].isna()), 
        "Species_Name"] = "Danio rerio"
    stats.loc[
        stats["Proteome_ID"].str.startswith("UP000001554"), 
        ["Proteome_ID"]] = "UP000001554"
    stats.loc[
        (stats["Proteome_ID"] == "UP000001554") & (stats["Tax_ID"].isna()), 
        ["Tax_ID"]] = "7739"
    stats.loc[
        (stats["Proteome_ID"] == "UP000001554") & (stats["Species_Name"].isna()), 
        ["Species_Name"]] = "Branchiostoma floridae"
    stats["Species_Name"] = stats["Species_Name"].apply(lambda x: x.split("(")[0].strip())

    # Saving the mapping file
    out_file_path = os.path.join(dir_name, "species_names_qfo.csv") 
    stats.to_csv(out_file_path, index=False)
    logger.info(f"Saving proteome id to species name mapping: {out_file_path}")
    return out_file_path
    

def clean_qfo_dir(qfo_dir, logger):
    """Keep only the canonical protein FASTA files in the directory"""

    qfo_dir = Path(qfo_dir).resolve()
    if not qfo_dir.exists() or not qfo_dir.is_dir():
        logger.error(f"QfO directory not found or not a directory: {qfo_dir}")
        sys.exit(1)
    
    kingdoms = ["Archaea", "Bacteria", "Eukaryota"]
    extensions = ["DNA.fasta", ".gene2acc", ".xml", ".idmapping", "additional.fasta", "DNA.miss"]

    for kingdom in kingdoms:
        item_dir = qfo_dir / kingdom
        if not item_dir.exists():
            logger.warning(f"Skipping missing kingdom directory: {item_dir}")
            continue

        dest_dir = qfo_dir / "extra_info" / item_dir.name
        dest_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Moving additional files from {item_dir} to {dest_dir}")
        moved_count = 0

        for file in item_dir.iterdir():
            if file.is_file() and any(file.name.endswith(ext) for ext in extensions):
                try:
                    target_path = dest_dir / file.name
                    shutil.move(str(file), str(target_path))
                    moved_count += 1
                except Exception as e:
                    logger.error(f"Failed to move {file.name}: {e}")
    
        if moved_count == 0:
            logger.info("No matching file found with given extensions")
        else:
            logger.info(f"Successfully moved {moved_count} files from {item_dir} to {dest_dir}")

         