#!/bin/bash
# Results go to $OUTPUT_DIR/<model name>/temperature_<t>/
set -e
cd "$(dirname "$0")"

BASE_MODEL=EleutherAI/gpt-j-6b
DATASET=wiki-merged                  # folder in datasets/: its titles are the prompts, its articles the knowledge source
TEMPERATURES=(0.3)
NUM_SAMPLES=5                        # generations per title
MAX_NEW_TOKENS=128
MAX_TOPICS=3                         # 0 = all titles; e.g. 5 for a quick check
SCORER=retrieval+metallama           # Llama-3.1-8B-Instruct
N_REPEAT=2                           # times each generation is scored
OUTPUT_DIR=/scratch/jhu/afield6/kramesh3/dp-fact/privacy-hallucination-tradeoff/rq1
DB=$OUTPUT_DIR/$DATASET.db

# Build the knowledge database of the original articles (only the first time)
if [ ! -f "$DB" ]; then
    mkdir -p "$OUTPUT_DIR"
    (cd .. && python -m factuality_eval.build_db --data "datasets/$DATASET" --db_path "$DB" --title_field title --text_field content)
fi

# Generate with one model, then score its generations
run_model() {
    name=$1
    lora_path=$2
    for temperature in "${TEMPERATURES[@]}"; do
        out=$OUTPUT_DIR/$name/temperature_$temperature
        python generate.py --base_model "$BASE_MODEL" --lora_path "$lora_path" --dataset "../datasets/$DATASET" \
            --temperature "$temperature" --num_samples "$NUM_SAMPLES" --max_new_tokens "$MAX_NEW_TOKENS" \
            --max_topics "$MAX_TOPICS" --output_csv "$out/generations.csv"
        python factscore.py --generations_csv "$out/generations.csv" --db_path "$DB" --scorer "$SCORER" \
            --n_repeat "$N_REPEAT" --cache_dir "$OUTPUT_DIR/cache" --output_prefix "$out/factscore"
    done
}

# Models to run: a short name, then the LoRA adapter folder saved by train/train.sh ("" = the base model alone)
run_model base ""
# run_model eps_8   /path/to/..._target_epsilon_8.0_..._layers_None_to_end
# run_model eps_16  /path/to/..._target_epsilon_16.0_..._layers_None_to_end
# run_model eps_inf /path/to/..._layers_None_to_end
