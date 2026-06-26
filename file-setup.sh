#!/bin/bash

# A list of files to be created for the project structure
list_of_files=(
    "src/__init__.py"
    "src/components/__init__.py"
    "src/components/data_ingestion.py"
    "src/components/data_transformation.py"
    "src/components/model_trainer.py"
    "src/components/model_monitoring.py"
    "src/pipelines/__init__.py"
    "src/pipelines/training_pipeline.py"
    "src/pipelines/prediction_pipeline.py"
    "src/exception.py"
    "src/logger.py"
    "src/utils.py"
    "main.py"
)

# Loop through each file path in the list
for filepath in "${list_of_files[@]}"; do
    #Extract the directory path from the file path
    filedir=$(dirname "$filepath")
    # Create the directory if it doesn't already exist
    # The '-p' flag ensures that parent directories are also created as needed
    mkdir -p "$filedir"
    # Create the file only if it does not exist
    if [ ! -f "$filepath" ]; then
        touch "$filepath"
        echo "Creating file: $filepath"
    else 
        echo "File already exists: $filepath"
    fi
done

echo "Project structure setup is complete."