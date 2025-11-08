#!/bin/bash

command_prefix="uv run style_transfer.py"
content_img="style_transfer_data/tarjen.jpg"
style_img="style_transfer_data/soyo.jpg"
output_dir="style_transfer_layers"

for content_layer in c1 c4 c7; do
    for style_layer in s1s2s3s4s5 s5s6s7s8s9 s9s10s11s12s13; do
        $command_prefix $content_img $style_img -o=$output_dir/$content_layer$style_layer -l=$content_layer$style_layer
    done
done

uv run style_transfer_assort.py style_transfer_layers/ fig/style_transfer_layers --grid