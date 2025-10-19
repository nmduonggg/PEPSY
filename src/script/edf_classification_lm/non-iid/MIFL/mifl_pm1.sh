python main.py \
    --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
    --model mifl_contrastive2 \
    --algorithm multimodal.edf_classification_lm.baselines.mifl_contrastive2 \
    --sample uniform \
    --aggregate other \
    --num_rounds 500 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.1 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 128 \
    --test_batch_size 128 \
    --gpu 2 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.2 \
    --pm 1.0 \
    --graph_quantile 0.0 \
    --wandb &

python main.py \
    --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
    --model mifl_contrastive2 \
    --algorithm multimodal.edf_classification_lm.baselines.mifl_contrastive2 \
    --sample uniform \
    --aggregate other \
    --num_rounds 500 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.1 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 128 \
    --test_batch_size 128 \
    --gpu 2 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.4 \
    --pm 1.0 \
    --graph_quantile 0.0 \
    --wandb &

python main.py \
    --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
    --model mifl_contrastive2 \
    --algorithm multimodal.edf_classification_lm.baselines.mifl_contrastive2 \
    --sample uniform \
    --aggregate other \
    --num_rounds 500 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.1 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 128 \
    --test_batch_size 128 \
    --gpu 2 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.6 \
    --pm 1.0 \
    --graph_quantile 0.0 \
    --wandb &

python main.py \
    --task edf_classification_lm_cnum32_dist1_skew0.5_seed0_full_modal_local_missing \
    --model mifl_contrastive2 \
    --algorithm multimodal.edf_classification_lm.baselines.mifl_contrastive2 \
    --sample uniform \
    --aggregate other \
    --num_rounds 500 \
    --proportion 0.33 \
    --num_epochs 3 \
    --learning_rate 0.1 \
    --lr_scheduler 0 \
    --learning_rate_decay 1.0 \
    --batch_size 128 \
    --test_batch_size 128 \
    --gpu 2 \
    --seed 1234 \
    --fedmsplit_prox_lambda 0.01 \
    --ps 0.8 \
    --pm 1.0 \
    --graph_quantile 0.0 \
    --wandb &

# python main.py \
#     --task edf_classification_lm_cnum32_dist0_skew0_seed0_full_modal_local_missing \
#     --model mifl_contrastive2 \
#     --algorithm multimodal.edf_classification_lm.baselines.mifl_contrastive2 \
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
#     --pm 1.0 \
#     --graph_quantile 0.0 \
#     --wandb &