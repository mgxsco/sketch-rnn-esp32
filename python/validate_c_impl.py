#!/usr/bin/env python3
"""
Validate C implementation against Python reference.

This script generates test vectors and expected outputs that can be used
to verify the C implementation produces matching results.

Usage:
    python validate_c_impl.py --model models/cat_model.pt --output ../test/test_vectors.h
"""

import argparse
import json
import os
import numpy as np
import torch
from train_tiny_sketch_rnn import SketchRNNDecoder


def generate_test_vectors(model_path, output_path, num_tests=5):
    """Generate test vectors for C implementation validation."""
    device = 'cpu'

    # Load model (weights_only=False needed for numpy scalars in checkpoint)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    args = checkpoint['args']
    state_dict = checkpoint['model_state_dict']

    model = SketchRNNDecoder(
        hidden_size=args['hidden'],
        num_mixtures=args['mixtures']
    )
    model.load_state_dict(state_dict)
    model.eval()

    hidden_size = args['hidden']
    num_mixtures = args['mixtures']

    print(f"Model: hidden={hidden_size}, mixtures={num_mixtures}")

    # Test 1: LSTM single step
    print("\nGenerating LSTM test vectors...")

    lstm_tests = []
    for i in range(num_tests):
        # Random input and initial state
        np.random.seed(i)
        x = torch.randn(1, 1, 5)
        h0 = torch.randn(1, 1, hidden_size)
        c0 = torch.randn(1, 1, hidden_size)

        # Forward pass
        with torch.no_grad():
            output, (h_out, c_out) = model.lstm(x, (h0, c0))

        lstm_tests.append({
            'input': x[0, 0].numpy().tolist(),
            'h_in': h0[0, 0].numpy().tolist(),
            'c_in': c0[0, 0].numpy().tolist(),
            'h_out': h_out[0, 0].numpy().tolist(),
            'c_out': c_out[0, 0].numpy().tolist()
        })

    # Test 2: MDN forward
    print("Generating MDN test vectors...")

    mdn_tests = []
    for i in range(num_tests):
        np.random.seed(i + 100)
        h = torch.randn(1, 1, hidden_size)

        with torch.no_grad():
            # Get raw output
            raw = model.mdn_output(h)

        mdn_tests.append({
            'hidden': h[0, 0].numpy().tolist(),
            'raw_output': raw[0, 0].numpy().tolist()
        })

    # Test 3: Full generation (first 10 strokes)
    print("Generating full sequence test vectors...")

    gen_tests = []
    for i in range(num_tests):
        torch.manual_seed(i + 200)
        np.random.seed(i + 200)

        strokes = model.sample(max_len=10, temperature=0.4, device=device)

        gen_tests.append({
            'seed': i + 200,
            'temperature': 0.4,
            'strokes': strokes.tolist()
        })

    # Save as JSON for easy loading in other tools
    test_data = {
        'config': {
            'hidden_size': hidden_size,
            'num_mixtures': num_mixtures,
            'input_size': 5
        },
        'lstm_tests': lstm_tests,
        'mdn_tests': mdn_tests,
        'generation_tests': gen_tests
    }

    json_path = output_path.replace('.h', '.json')
    with open(json_path, 'w') as f:
        json.dump(test_data, f, indent=2)
    print(f"Saved JSON: {json_path}")

    # Generate C header with test vectors
    generate_c_header(test_data, output_path)
    print(f"Saved C header: {output_path}")


def generate_c_header(test_data, output_path):
    """Generate C header file with test vectors."""
    with open(output_path, 'w') as f:
        f.write("// Auto-generated test vectors for Sketch-RNN validation\n")
        f.write("// Do not edit manually\n\n")
        f.write("#ifndef TEST_VECTORS_H\n")
        f.write("#define TEST_VECTORS_H\n\n")

        config = test_data['config']
        f.write(f"#define TEST_HIDDEN_SIZE {config['hidden_size']}\n")
        f.write(f"#define TEST_NUM_MIXTURES {config['num_mixtures']}\n")
        f.write(f"#define TEST_MDN_OUTPUT_SIZE ({config['num_mixtures']} * 6 + 3)\n\n")

        # LSTM tests
        f.write(f"#define NUM_LSTM_TESTS {len(test_data['lstm_tests'])}\n\n")

        for i, test in enumerate(test_data['lstm_tests']):
            write_array(f, f"lstm_test_{i}_input", test['input'])
            write_array(f, f"lstm_test_{i}_h_in", test['h_in'])
            write_array(f, f"lstm_test_{i}_c_in", test['c_in'])
            write_array(f, f"lstm_test_{i}_h_out", test['h_out'])
            write_array(f, f"lstm_test_{i}_c_out", test['c_out'])
            f.write("\n")

        # MDN tests
        f.write(f"#define NUM_MDN_TESTS {len(test_data['mdn_tests'])}\n\n")

        for i, test in enumerate(test_data['mdn_tests']):
            write_array(f, f"mdn_test_{i}_hidden", test['hidden'])
            write_array(f, f"mdn_test_{i}_output", test['raw_output'])
            f.write("\n")

        f.write("#endif // TEST_VECTORS_H\n")


def write_array(f, name, arr, precision=8):
    """Write a C array."""
    f.write(f"static const float {name}[] = {{\n    ")
    for i, v in enumerate(arr):
        f.write(f"{v:.{precision}f}f")
        if i < len(arr) - 1:
            f.write(", ")
        if (i + 1) % 6 == 0 and i < len(arr) - 1:
            f.write("\n    ")
    f.write("\n};\n")


def main():
    parser = argparse.ArgumentParser(description='Generate validation test vectors')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--output', type=str, default='test_vectors.h',
                        help='Output file path')
    parser.add_argument('--num', type=int, default=5,
                        help='Number of test cases per category')

    args = parser.parse_args()

    generate_test_vectors(args.model, args.output, args.num)


if __name__ == '__main__':
    main()
