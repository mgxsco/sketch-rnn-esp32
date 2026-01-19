#!/usr/bin/env python3
"""
Visualization utilities for Sketch-RNN drawings.

Usage:
    python visualize.py --model models/cat_model.pt --num 5 --output drawings/
    python visualize.py --json strokes.json --output drawing.svg
"""

import argparse
import json
import os
import numpy as np
import torch
from train_tiny_sketch_rnn import SketchRNNDecoder
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def strokes_to_lines(strokes, scale=1.0):
    """Convert stroke-3 format to line segments for plotting."""
    lines = []
    colors = []
    x, y = 0.0, 0.0
    current_line = [(x, y)]

    for dx, dy, pen in strokes:
        x += dx * scale
        y += dy * scale

        if pen == 0:  # pen down
            current_line.append((x, y))
        elif pen == 1:  # pen up
            if len(current_line) > 1:
                lines.append(current_line)
                colors.append('black')
            current_line = [(x, y)]
        else:  # pen end
            if len(current_line) > 1:
                lines.append(current_line)
                colors.append('black')
            break

    return lines


def plot_drawing(strokes, scale=1.0, ax=None, linewidth=2):
    """Plot a drawing from strokes."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    lines = strokes_to_lines(strokes, scale)

    for line in lines:
        xs, ys = zip(*line)
        ax.plot(xs, ys, 'k-', linewidth=linewidth)

    ax.set_aspect('equal')
    ax.axis('off')
    ax.invert_yaxis()  # Match SVG coordinate system

    return ax


def strokes_to_svg(strokes, scale=1.0, stroke_width=2):
    """Convert strokes to SVG string."""
    # Find bounding box
    x, y = 0.0, 0.0
    min_x, max_x, min_y, max_y = 0, 0, 0, 0

    for dx, dy, pen in strokes:
        x += dx * scale
        y += dy * scale
        min_x, max_x = min(min_x, x), max(max_x, x)
        min_y, max_y = min(min_y, y), max(max_y, y)

    # Add padding
    padding = 20
    width = max_x - min_x + 2 * padding
    height = max_y - min_y + 2 * padding
    offset_x = -min_x + padding
    offset_y = -min_y + padding

    # Build path
    x, y = offset_x, offset_y
    path_data = f"M {x:.2f} {y:.2f}"
    pen_down = True

    for dx, dy, pen in strokes:
        new_x = x + dx * scale
        new_y = y + dy * scale

        if pen_down:
            path_data += f" L {new_x:.2f} {new_y:.2f}"
        else:
            path_data += f" M {new_x:.2f} {new_y:.2f}"

        x, y = new_x, new_y

        if pen == 0:
            pen_down = True
        elif pen == 1:
            pen_down = False
        else:
            break

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">
  <rect width="100%" height="100%" fill="white"/>
  <path d="{path_data}" fill="none" stroke="black" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"/>
</svg>'''

    return svg


def generate_samples(model_path, num_samples=5, temperature=0.4, max_len=200,
                    output_dir=None):
    """Generate sample drawings from trained model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model (weights_only=False needed for numpy scalars in checkpoint)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    args = checkpoint['args']
    scale = checkpoint['scale']

    model = SketchRNNDecoder(
        hidden_size=args['hidden'],
        num_mixtures=args['mixtures']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded model: hidden={args['hidden']}, mixtures={args['mixtures']}")
    print(f"Scale factor: {scale}")

    samples = []
    for i in range(num_samples):
        strokes = model.sample(max_len=max_len, temperature=temperature, device=device)
        samples.append(strokes)
        print(f"Sample {i+1}: {len(strokes)} strokes")

    # Output
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # Save as SVG
        for i, strokes in enumerate(samples):
            svg = strokes_to_svg(strokes, scale)
            svg_path = os.path.join(output_dir, f"sample_{i+1}.svg")
            with open(svg_path, 'w') as f:
                f.write(svg)
            print(f"Saved {svg_path}")

        # Save as JSON
        json_path = os.path.join(output_dir, "samples.json")
        with open(json_path, 'w') as f:
            json.dump([s.tolist() for s in samples], f)
        print(f"Saved {json_path}")

        # Plot grid
        cols = min(5, num_samples)
        rows = (num_samples + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
        axes = np.array(axes).flatten()

        for i, (strokes, ax) in enumerate(zip(samples, axes)):
            plot_drawing(strokes, scale, ax)
            ax.set_title(f"Sample {i+1}")

        for ax in axes[len(samples):]:
            ax.axis('off')

        plt.tight_layout()
        grid_path = os.path.join(output_dir, "samples_grid.png")
        plt.savefig(grid_path, dpi=150)
        print(f"Saved {grid_path}")

    return samples


def visualize_json(json_path, output_path=None):
    """Visualize strokes from JSON file."""
    with open(json_path) as f:
        data = json.load(f)

    # Handle both list of strokes and list of drawings
    if isinstance(data[0], dict):
        # Single drawing as list of stroke dicts
        strokes = np.array([[s['dx'], s['dy'], s['pen']] for s in data])
        drawings = [strokes]
    elif isinstance(data[0], list) and isinstance(data[0][0], dict):
        # List of drawings
        drawings = [np.array([[s['dx'], s['dy'], s['pen']] for s in d]) for d in data]
    else:
        # Assume raw stroke-3 format
        drawings = [np.array(data)]

    # Plot
    num_drawings = len(drawings)
    cols = min(5, num_drawings)
    rows = (num_drawings + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))

    if num_drawings == 1:
        axes = [axes]
    else:
        axes = np.array(axes).flatten()

    for i, (strokes, ax) in enumerate(zip(drawings, axes)):
        plot_drawing(strokes, scale=1.0, ax=ax)
        ax.set_title(f"Drawing {i+1} ({len(strokes)} strokes)")

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize Sketch-RNN drawings')
    parser.add_argument('--model', type=str, help='Path to trained model')
    parser.add_argument('--json', type=str, help='Path to JSON strokes file')
    parser.add_argument('--num', type=int, default=5, help='Number of samples')
    parser.add_argument('--temp', type=float, default=0.4, help='Temperature')
    parser.add_argument('--output', type=str, default='drawings',
                        help='Output directory or file')

    args = parser.parse_args()

    if args.model:
        generate_samples(args.model, args.num, args.temp, output_dir=args.output)
    elif args.json:
        visualize_json(args.json, args.output if args.output != 'drawings' else None)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
