#!/bin/bash

directory="style_transfer_data"
command_prefix="uv run style_transfer.py"

for i in "$directory"/*; do
    for j in "$directory"/*; do
        # 确保i和j是文件（而不是目录）
        if [ -f "$i" ] && [ -f "$j" ]; then
            $command_prefix $i $j
        fi
    done
done

uv run style_transfer_assort.py style_transfer_results/ fig/style_transfer_grid --grid