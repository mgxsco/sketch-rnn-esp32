#!/usr/bin/env python3
"""
Export Sketch-RNN weights to C header files for ESP32.

Outputs:
    - sketch_rnn_weights.h: Weight arrays in C format
    - sketch_rnn_weights.bin: Raw binary weights for filesystem loading

Usage:
    python export_weights.py --model models/cat_model.pt --output ../esp32/components/sketch_rnn
"""

import argparse
import os
import struct
import numpy as np
import torch


def export_to_c_header(model_path, output_dir, quantize='float16'):
    """Export model weights to C header file."""

    # Load model (weights_only=False needed for numpy scalars in checkpoint)
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict']
    args = checkpoint['args']
    scale = checkpoint['scale']

    hidden_size = args['hidden']
    num_mixtures = args['mixtures']

    print(f"Model config: hidden={hidden_size}, mixtures={num_mixtures}")
    print(f"Scale factor: {scale}")

    os.makedirs(output_dir, exist_ok=True)

    # Extract LSTM weights
    # PyTorch LSTM stores weights as [4*hidden, input] and [4*hidden, hidden]
    # Gates order: input, forget, cell, output (i, f, g, o)
    lstm_weight_ih = state_dict['lstm.weight_ih_l0'].numpy()  # [4*H, 5]
    lstm_weight_hh = state_dict['lstm.weight_hh_l0'].numpy()  # [4*H, H]
    lstm_bias_ih = state_dict['lstm.bias_ih_l0'].numpy()      # [4*H]
    lstm_bias_hh = state_dict['lstm.bias_hh_l0'].numpy()      # [4*H]

    # Combine biases
    lstm_bias = lstm_bias_ih + lstm_bias_hh  # [4*H]

    # MDN weights
    mdn_weight = state_dict['mdn_output.weight'].numpy()  # [6*M+3, H]
    mdn_bias = state_dict['mdn_output.bias'].numpy()      # [6*M+3]

    # Quantization
    if quantize == 'float16':
        dtype = np.float16
        c_type = 'uint16_t'  # Store as raw bits
        fmt = '<e'  # little-endian float16
    elif quantize == 'int8':
        # Find scale factors for int8
        all_weights = np.concatenate([
            lstm_weight_ih.flatten(),
            lstm_weight_hh.flatten(),
            lstm_bias.flatten(),
            mdn_weight.flatten(),
            mdn_bias.flatten()
        ])
        w_scale = np.abs(all_weights).max() / 127.0
        dtype = np.int8
        c_type = 'int8_t'
        fmt = 'b'
    else:
        dtype = np.float32
        c_type = 'float'
        fmt = '<f'

    def quantize_array(arr, name):
        if quantize == 'int8':
            return (arr / w_scale).clip(-127, 127).astype(np.int8)
        elif quantize == 'float16':
            return arr.astype(np.float16)
        else:
            return arr.astype(np.float32)

    # Generate C header
    header_path = os.path.join(output_dir, 'sketch_rnn_weights.h')
    with open(header_path, 'w') as f:
        f.write("// Auto-generated Sketch-RNN weights\n")
        f.write("// Do not edit manually\n\n")
        f.write("#ifndef SKETCH_RNN_WEIGHTS_H\n")
        f.write("#define SKETCH_RNN_WEIGHTS_H\n\n")
        f.write("#include <stdint.h>\n\n")

        # Config defines
        f.write(f"#define SKETCH_RNN_HIDDEN_SIZE {hidden_size}\n")
        f.write(f"#define SKETCH_RNN_INPUT_SIZE 5\n")
        f.write(f"#define SKETCH_RNN_NUM_MIXTURES {num_mixtures}\n")
        f.write(f"#define SKETCH_RNN_MDN_OUTPUT_SIZE ({num_mixtures} * 6 + 3)\n")
        f.write(f"#define SKETCH_RNN_SCALE {scale}f\n")

        if quantize == 'int8':
            f.write(f"#define SKETCH_RNN_WEIGHT_SCALE {w_scale}f\n")
            f.write(f"#define SKETCH_RNN_INT8 1\n")
        elif quantize == 'float16':
            f.write(f"#define SKETCH_RNN_FLOAT16 1\n")
        else:
            f.write(f"#define SKETCH_RNN_FLOAT32 1\n")

        f.write(f"\n// Quantization: {quantize}\n")
        f.write(f"typedef {c_type} weight_t;\n\n")

        def write_array(name, arr):
            arr_q = quantize_array(arr, name)
            f.write(f"// Shape: {arr.shape}, {arr.size} elements\n")

            if quantize == 'float16':
                # Store as hex for float16 - use view to get correct uint16 representation
                f.write(f"static const uint16_t {name}[] = {{\n    ")
                hex_vals = [f"0x{v.view(np.uint16):04x}" for v in arr_q.flatten()]
                for i, v in enumerate(hex_vals):
                    f.write(v)
                    if i < len(hex_vals) - 1:
                        f.write(", ")
                    if (i + 1) % 8 == 0 and i < len(hex_vals) - 1:
                        f.write("\n    ")
                f.write("\n};\n\n")
            else:
                f.write(f"static const {c_type} {name}[] = {{\n    ")
                vals = arr_q.flatten()
                for i, v in enumerate(vals):
                    if quantize == 'int8':
                        f.write(f"{int(v)}")
                    else:
                        f.write(f"{v:.8f}f")
                    if i < len(vals) - 1:
                        f.write(", ")
                    if (i + 1) % 8 == 0 and i < len(vals) - 1:
                        f.write("\n    ")
                f.write("\n};\n\n")

        # Write LSTM weights (transposed for efficient access)
        f.write("// LSTM input weights [input_size, 4*hidden_size]\n")
        write_array("lstm_weight_ih", lstm_weight_ih.T)

        f.write("// LSTM hidden weights [hidden_size, 4*hidden_size]\n")
        write_array("lstm_weight_hh", lstm_weight_hh.T)

        f.write("// LSTM biases [4*hidden_size]\n")
        write_array("lstm_bias", lstm_bias)

        f.write("// MDN output weights [hidden_size, mdn_output_size]\n")
        write_array("mdn_weight", mdn_weight.T)

        f.write("// MDN output biases [mdn_output_size]\n")
        write_array("mdn_bias", mdn_bias)

        f.write("#endif // SKETCH_RNN_WEIGHTS_H\n")

    print(f"Wrote C header to {header_path}")

    # Also write binary file for filesystem loading
    bin_path = os.path.join(output_dir, 'sketch_rnn_weights.bin')
    with open(bin_path, 'wb') as f:
        # Header
        f.write(struct.pack('<I', hidden_size))
        f.write(struct.pack('<I', num_mixtures))
        f.write(struct.pack('<f', scale))

        if quantize == 'int8':
            f.write(struct.pack('<f', w_scale))

        # Write arrays
        def write_bin_array(arr):
            arr_q = quantize_array(arr, '')
            f.write(arr_q.tobytes())

        write_bin_array(lstm_weight_ih.T)
        write_bin_array(lstm_weight_hh.T)
        write_bin_array(lstm_bias)
        write_bin_array(mdn_weight.T)
        write_bin_array(mdn_bias)

    bin_size = os.path.getsize(bin_path)
    print(f"Wrote binary weights to {bin_path} ({bin_size:,} bytes)")

    # Summary
    total_params = (lstm_weight_ih.size + lstm_weight_hh.size +
                   lstm_bias.size + mdn_weight.size + mdn_bias.size)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Binary size: {bin_size:,} bytes")

    return header_path, bin_path


def main():
    parser = argparse.ArgumentParser(description='Export Sketch-RNN weights to C')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model .pt file')
    parser.add_argument('--output', type=str, default='.',
                        help='Output directory')
    parser.add_argument('--quantize', type=str, default='float16',
                        choices=['float32', 'float16', 'int8'],
                        help='Weight quantization')

    args = parser.parse_args()

    export_to_c_header(args.model, args.output, args.quantize)


if __name__ == '__main__':
    main()
