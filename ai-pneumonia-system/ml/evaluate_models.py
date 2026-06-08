import torch
import os
import sys
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

# Add parent directory to path to import models
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from ml.models import MultimodalResNet, MultimodalDenseNet, MultimodalEfficientNet
from ml.train_pytorch import MultimodalPneumoniaDataset, get_transforms, XRAY_DIR, CT_DIR, WEIGHTS_DIR

def evaluate_all():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔍 Evaluating Models on Device: {device}")
    
    # Load Validation Dataset
    val_dataset = MultimodalPneumoniaDataset(XRAY_DIR, CT_DIR, split="val", transform=get_transforms(is_train=False))
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    models_to_eval = {
        "ResNet50": (MultimodalResNet(pretrained=False), "multimodalresnet_best.pth"),
        "DenseNet121": (MultimodalDenseNet(pretrained=False), "multimodaldensenet_best.pth"),
        "EfficientNetB0": (MultimodalEfficientNet(pretrained=False), "multimodalefficientnet_best.pth")
    }
    
    print("\n" + "="*60)
    print(f"{'Architecture':<20} | {'Acc':<8} | {'Prec':<8} | {'Rec':<8} | {'F1':<8} | {'AUC':<8}")
    print("-" * 60)
    
    for name, (model, weight_file) in models_to_eval.items():
        weight_path = os.path.join(WEIGHTS_DIR, weight_file)
        if not os.path.exists(weight_path):
            print(f"{name:<20} | weights not found at {weight_path}")
            continue
            
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.to(device)
        model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for x_img, c_img, labels in val_loader:
                x_img, c_img, labels = x_img.to(device), c_img.to(device), labels.to(device)
                outputs = model(x_img, c_img)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                _, preds = torch.max(outputs, 1)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        
        acc = (all_labels == all_preds).mean()
        # Binary classification metrics
        tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        auc = roc_auc_score(all_labels, all_probs)
        
        print(f"{name:<20} | {acc:.2%} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {auc:.3f}")

    print("="*60)
    print("\n✅ Final Evaluation Complete. Use these metrics for your Table 1 in the project report.")

if __name__ == "__main__":
    evaluate_all()
