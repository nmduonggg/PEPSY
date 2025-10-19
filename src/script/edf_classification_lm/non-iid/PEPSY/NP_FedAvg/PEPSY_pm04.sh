# python generate_fedtask.py \
#     --benchmark edf_classification_lm \
#     --dist 0 \
#     --skew 0.0 \
#     --num_clients 32 \
#     --seed 0 \

python main.py \
    --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
    --model pepsy \
    --algorithm multimodal.edf_classification_lm.pepsy.probabilistic_prompt_1enc_12enc_emb \
    --sample uniform \
    --aggregate other \
    --num_rounds 500 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.01 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 128 \
    --test_batch_size 128 \
    --gpu 1 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.2 \
    --pm 0.4 \
    --graph_quantile 0.0 \
    --contrastive_weight 0.1 \
    --num_outer_loops 5 \
    --num_fedavg_rounds 0 \
    --wandb 

# python main.py \
#     --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
#     --model pepsy \
#     --algorithm multimodal.edf_classification_lm.pepsy.probabilistic_prompt_1enc_12enc_emb \
#     --sample uniform \
#     --aggregate other \
#     --num_rounds 500 \
#     --proportion 0.33 \
#     --num_epochs 3 \
#     --learning_rate 0.1 \
#     --lr_scheduler 0 \
#     --learning_rate_decay 1.0 \
#     --batch_size 128 \
#     --test_batch_size 128 \
#     --gpu 0 \
#     --seed 1234 \
#     --fedmsplit_prox_lambda 0.01 \
#     --ps 0.4 \
#     --pm 0.4 \
#     --graph_quantile 0.0 \
#     --contrastive_weight 0.15 \
#     --num_outer_loops 5 \
#     --num_fedavg_rounds 0 \
#     --wandb 

# python main.py \
#     --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
#     --model pepsy \
#     --algorithm multimodal.edf_classification_lm.pepsy.probabilistic_prompt_1enc_12enc_emb \
#     --sample uniform \
#     --aggregate other \
#     --num_rounds 500 \
#     --proportion 0.33 \
#     --num_epochs 3 \
#     --learning_rate 0.1 \
#     --lr_scheduler 0 \
#     --learning_rate_decay 1.0 \
#     --batch_size 128 \
#     --test_batch_size 128 \
#     --gpu 1 \
#     --seed 1234 \
#     --fedmsplit_prox_lambda 0.01 \
#     --ps 0.6 \
#     --pm 0.4 \
#     --graph_quantile 0.0 \
#     --contrastive_weight 0.15 \
#     --num_outer_loops 5 \
#     --num_fedavg_rounds 0 \
#     --wandb &

# python main.py \
#     --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
#     --model pepsy \
#     --algorithm multimodal.edf_classification_lm.pepsy.probabilistic_prompt_1enc_12enc_emb \
#     --sample uniform \
#     --aggregate other \
#     --num_rounds 500 \
#     --proportion 0.33 \
#     --num_epochs 3 \
#     --learning_rate 0.1 \
#     --lr_scheduler 0 \
#     --learning_rate_decay 1.0 \
#     --batch_size 128 \
#     --test_batch_size 128 \
#     --gpu 2 \
#     --seed 1234 \
#     --fedmsplit_prox_lambda 0.01 \
#     --ps 0.8 \
#     --pm 0.4 \
#     --graph_quantile 0.0 \
#     --contrastive_weight 0.15 \
#     --num_outer_loops 5 \
#     --num_fedavg_rounds 0 \
#     --wandb &

# python main.py \
#     --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
#     --model pepsy \
#     --algorithm multimodal.edf_classification_lm.pepsy.probabilistic_prompt_1enc_12enc_emb \
#     --sample uniform \
#     --aggregate other \
#     --num_rounds 500 \
#     --proportion 0.33 \
#     --num_epochs 3 \
#     --learning_rate 0.1 \
#     --lr_scheduler 0 \
#     --learning_rate_decay 1.0 \
#     --batch_size 128 \
#     --test_batch_size 128 \
#     --gpu 2 \
#     --seed 1234 \
#     --fedmsplit_prox_lambda 0.01 \
#     --ps 1.0 \
#     --pm 0.4 \
#     --graph_quantile 0.0 \
#     --contrastive_weight 0.15 \
#     --num_outer_loops 5 \
#     --num_fedavg_rounds 0 \
#     --wandb &