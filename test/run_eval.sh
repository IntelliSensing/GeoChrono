#!/bin/bash
# Run evaluation script for Remote Sensing Temporal Analysis Benchmark

# Default values
MODEL="qwen3vl-8b"
TASKS=""
MAX_SAMPLES=""
OUTPUT_DIR=""
VERBOSE=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model)
            MODEL="$2"
            shift 2
            ;;
        -t|--tasks)
            TASKS="$2"
            shift 2
            ;;
        -n|--max-samples)
            MAX_SAMPLES="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -v|--verbose)
            VERBOSE="--verbose"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  -m, --model MODEL        Model to use (default: qwen3vl-8b)"
            echo "  -t, --tasks TASKS        Space-separated list of task files"
            echo "  -n, --max-samples N      Max samples per task (for testing)"
            echo "  -o, --output-dir DIR     Output directory"
            echo "  -v, --verbose            Verbose output"
            echo "  -h, --help               Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Build command
CMD="python evaluate.py --model $MODEL"

if [ -n "$TASKS" ]; then
    CMD="$CMD --tasks $TASKS"
fi

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max-samples $MAX_SAMPLES"
fi

if [ -n "$OUTPUT_DIR" ]; then
    CMD="$CMD --output-dir $OUTPUT_DIR"
fi

if [ -n "$VERBOSE" ]; then
    CMD="$CMD $VERBOSE"
fi

echo "Running: $CMD"
cd "$(dirname "$0")"
$CMD
