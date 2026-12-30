# eval_mine.py
# Αξιολόγηση του ΔΙΚΟΥ ΜΑΣ transfer-learned μοντέλου στο test set,
# με τον ίδιο ακριβώς τρόπο που το κάνει το script.py των συγγραφέων.

from gpro.predictor.deepstarr2.deepstarr2_binary import DeepSTARR2_binary_language, open_binary
from sklearn.metrics import precision_recall_curve, auc

D = "./datasets/EnhancerActivity_models_training_data/"
test_seq = D + "Test_seq.txt"
test_exp = D + "Test_exp_epidermis.txt"
expr = open_binary(test_exp)

def prauc(model_path, label):
    model = DeepSTARR2_binary_language(length=1001, epoch=200, patience=20)
    pred = model.predict_input(model_path=model_path, inputs=test_seq)
    precision, recall, _ = precision_recall_curve(expr, pred)
    val = auc(recall, precision)
    print(f"{label:<40} PR-AUC = {val:.7f}")
    return val

print()
mine    = prauc("./checkpoints/deepstarr2_binary_mine/checkpoint.pth", "Δικό μας (transfer learning)")
theirs  = prauc("./checkpoints/deepstarr2_binary/checkpoint.pth",      "Συγγραφέων (transfer learning)")
random_ = prauc("./checkpoints/deepstarr2_random/checkpoint.pth",      "Συγγραφέων (random init)")
print()
print(f"Διαφορά (δικό μας - συγγραφέων): {mine - theirs:+.7f}")
print()