#!/bin/bash

# PSDF框架运行脚本

echo "======================================"
echo "PSDF Framework Training Script"
echo "======================================"

# 步骤1: 生成用户立场向量(首次运行时需要)
echo ""
echo "Step 1: Checking for stance vectors..."
if [ ! -f "dataset/twitter_glm/user_stance_vectors.pkl" ]; then
    echo "Stance vectors not found. Generating..."
    python preprocess_user_stance.py \
        --dataset_path /work/rappie/RAPPIE-main/RAPPIE/dataset/twitter_glm/Train_en_yw.txt \
        --model_path /root/autodl-tmp/chatglm-6b \
        --output_path dataset/twitter_glm/user_stance_vectors.pkl \
        --max_history 10
else
    echo "Stance vectors already exist, skipping generation."
fi

# # 步骤2: 运行基线模型(对比实验) - 不使用--use_psdf参数
# echo ""
# echo "Step 2: Running baseline (original RAPPIE)..."
# python classifier_twitter_glm_psdf.py \
#     --dataset dataset/twitter_glm \
#     --output_model_path other/classifier_baseline.bin \
#     --batch_size 8 \
#     --epochs_num 15 \
#     --learning_rate 7e-6 \
#     --dropout 0.5 \
#     --seed 42

# # 步骤3: 运行PSDF模型(只加微观模块)
# echo ""
# echo "Step 3: Running PSDF with dissonance only..."
# python classifier_twitter_glm_psdf.py \
#     --dataset dataset/twitter_glm \
#     --output_model_path other/classifier_psdf_micro.bin \
#     --batch_size 8 \
#     --epochs_num 15 \
#     --learning_rate 7e-6 \
#     --dropout 0.5 \
#     --seed 42 \
#     --use_psdf \
#     --dissonance_alpha 0.5 \
#     --beta 0.0 \
#     --stance_vector_path dataset/twitter_glm/user_stance_vectors.pkl

# 步骤4: 运行完整PSDF模型
echo ""
echo "Step 4: Running full PSDF framework..."
python classifier_twitter_glm_psdf.py \
    --dataset dataset/twitter_glm \
    --output_model_path other/classifier_psdf_full.bin \
    --batch_size 8 \
    --epochs_num 15 \
    --learning_rate 7e-6 \
    --dropout 0.5 \
    --seed 42 \
    --use_psdf \
    --dissonance_alpha 0.5 \
    --beta 0.5 \
    --stance_vector_path dataset/twitter_glm/user_stance_vectors.pkl

echo ""
echo "======================================"
echo "Training completed!"
echo "Check logger/logger_psdf.txt for results"
echo "======================================"