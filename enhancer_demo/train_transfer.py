# train_transfer.py
# Εκπαίδευση του activity model με transfer learning από το checkpoint
# προσβασιμότητας, για έως 200 εποχές με πρόωρη διακοπή (patience=20).
# Στο τέλος τυπώνεται ο συνολικός χρόνος.

import sys
import time
import threading
from gpro.predictor.deepstarr2.deepstarr2_binary import DeepSTARR2_binary_language


def main():
    D = "./datasets/EnhancerActivity_models_training_data/"

    model = DeepSTARR2_binary_language(
        length=1001,
        batch_size=64,     # μειώστε σε 32 ή 16 αν προκύψει OOM
        epoch=200,           # μέγιστο πλήθος εποχών· η πρόωρη διακοπή σταματά νωρίτερα
        patience=20,
        model_name=sys.argv[1] if len(sys.argv) > 1 else "deepstarr2_binary_mine",   # ξεχωριστό όνομα, δεν πειράζει τα δικά τους
    )

    t0 = time.time()
    model.train_with_valid(
        train_dataset = D + "Train_seq.txt",
        train_labels  = D + "Train_exp_epidermis.txt",
        valid_dataset = D + "Val_seq.txt",
        valid_labels  = D + "Val_exp_epidermis.txt",
        savepath      = "./checkpoints/",
        transfer      = True,
        modelpath     = "./checkpoints/deepstarr2_fold9/checkpoint.pth",
    )
    dt = time.time() - t0
    print("\n=====================================")
    print(f"Συνολικός χρόνος: {dt/60:.1f} λεπτά")
    print("=====================================")


if __name__ == "__main__":
    threading.stack_size(64 * 1024 * 1024)
    t = threading.Thread(target=main)
    t.start()
    t.join()