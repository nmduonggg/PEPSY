python3 main.py \
    --task ptbxl_classification_lm_cnum32_dist0_skew0_seed0_full_modal_local_missing \
    --model MTM_1enc_emb_12enc_probabilistic_prompt_3comps_toSimProj_prompt_pool \
    --algorithm multimodal.ptbxl_classification_lm.MTM.probabilistic_prompt_1enc_12enc_emb \
    --sample uniform \
    --aggregate other \
    --num_rounds 1000 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.01 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 32 \
    --test_batch_size 32 \
    --gpu 0 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.2\
    --pm 1.0\
    --num_outer_loops 5 \
    --num_fedavg_rounds 0 \
    --graph_quantile 0.0 \
    --contrastive_weight 0.1\
    --wandb &

python3 main.py \
    --task ptbxl_classification_lm_cnum32_dist0_skew0_seed0_full_modal_local_missing \
    --model MTM_1enc_emb_12enc_probabilistic_prompt_3comps_toSimProj_prompt_pool \
    --algorithm multimodal.ptbxl_classification_lm.MTM.probabilistic_prompt_1enc_12enc_emb \
    --sample uniform \
    --aggregate other \
    --num_rounds 1000 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.01 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 32 \
    --test_batch_size 32 \
    --gpu 0 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.4\
    --pm 1.0\
    --num_outer_loops 5 \
    --num_fedavg_rounds 0 \
    --graph_quantile 0.0 \
    --contrastive_weight 0.1\
    --wandb &

python3 main.py \
    --task ptbxl_classification_lm_cnum32_dist0_skew0_seed0_full_modal_local_missing \
    --model MTM_1enc_emb_12enc_probabilistic_prompt_3comps_toSimProj_prompt_pool \
    --algorithm multimodal.ptbxl_classification_lm.MTM.probabilistic_prompt_1enc_12enc_emb \
    --sample uniform \
    --aggregate other \
    --num_rounds 1000 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.01 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 32 \
    --test_batch_size 32 \
    --gpu 0 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.6\
    --pm 1.0\
    --num_outer_loops 5 \
    --num_fedavg_rounds 0 \
    --graph_quantile 0.0 \
    --contrastive_weight 0.1\
    --wandb &

python3 main.py \
    --task ptbxl_classification_lm_cnum32_dist0_skew0_seed0_full_modal_local_missing \
    --model MTM_1enc_emb_12enc_probabilistic_prompt_3comps_toSimProj_prompt_pool \
    --algorithm multimodal.ptbxl_classification_lm.MTM.probabilistic_prompt_1enc_12enc_emb \
    --sample uniform \
    --aggregate other \
    --num_rounds 1000 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.01 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 32 \
    --test_batch_size 32 \
    --gpu 0 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.8\
    --pm 1.0\
    --num_outer_loops 5 \
    --num_fedavg_rounds 0 \
    --graph_quantile 0.0 \
    --contrastive_weight 0.1\
    --wandb &

# python3 main.py \
#     --task ptbxl_classification_lm_cnum32_dist0_skew0_seed0_full_modal_local_missing \
#     --model MTM_1enc_emb_12enc_probabilistic_prompt_3comps_toSimProj_prompt_pool \
#     --algorithm multimodal.ptbxl_classification_lm.MTM.probabilistic_prompt_1enc_12enc_emb \
#     --sample uniform \
#     --aggregate other \
#     --num_rounds 1000 \
#     --proportion 0.33 \
#     --num_epochs 3 \
#     --learning_rate 0.01 \
#     --lr_scheduler 0 \
#     --learning_rate_decay 1.0 \
#     --batch_size 32 \
#     --test_batch_size 32 \
#     --gpu 0 \
#     --seed 1234 \
#     --fedmsplit_prox_lambda 0.01 \
#     --ps 1.0\
#     --pm 1.0\
#     --num_outer_loops 5 \
#     --num_fedavg_rounds 10000000 \
#     --graph_quantile 0.0 \
#     --contrastive_weight 0.1\
#     --wandb &