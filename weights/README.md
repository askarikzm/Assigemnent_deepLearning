# Weights (Swin-T, fp16, split into <30 MB parts because of GitHub file limits)
- `swin_t_svmsmote_finetuned_fp16.pt.part_*` : best model selected by 5-fold CV on training data (Swin-T + SVM-SMOTE), fine-tuned on own data
- `swin_t_public_pretrained_fp16.pt.part_*`  : after pretraining on the merged public Raman data (starting point for Part 2)

Reassemble and load:
```bash
cat swin_t_svmsmote_finetuned_fp16.pt.part_* > swin_t_svmsmote_finetuned_fp16.pt
```
```python
import torch; from common import Net
net = Net("swin_t", pretrained=False); sd = torch.load("swin_t_svmsmote_finetuned_fp16.pt"); net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
```
Input: 512-pt spectrum on 500-1598 cm-1 (SG -> arPLS -> SNV) -> `common.scalogram` -> `common.to_input`. Class 1 = disease.
