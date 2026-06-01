import logging
from pathlib import Path
from datetime import datetime

# Internal scripts
from scripts.get_dataset import *
from utils import setup_logger



if __name__ == "__main__":
    logger = setup_logger(name="Download QfO 2022", stage="download", debug=False)

    try:
        # Download and unzip qfo 2022 dataset
        download_script = Path("scripts/download_qfo_2022_02.sh")
        run_bash_script(download_script, logger, script_task="download")

        # Create proteome -> species mapping
        stat_file = Path("qfo_2022/STATS")
        create_proteome_id_species_name_map(stat_file, logger)

        # Clean and reorganize dataset
        qfo_dir = Path("qfo_2022")
        clean_qfo_dir(qfo_dir, logger)

        logger.info("[INFO] Download successfully completed.")

    except Exception as e:
        logger.exception(f"Download failed: {e}")






