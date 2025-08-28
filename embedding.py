import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
import pandas as pd
import json
import time 
import logging
import sys
from wakepy import keep


def embedding(lang):
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler(f"output{lang}.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")

    name = 'wordfreq'
    context_window = 4

    # Load the dataset from the .pt file
    dataset = torch.load('_'.join([name, lang, str(context_window), 'dataset.pt']), weights_only=False)
    dataset = TensorDataset(dataset['input'], dataset['output'])

    train_size = int(0.8 * len(dataset))  # 80% for training
    test_size = int(0.1 * len(dataset))  # 10% for validation
    val_size = int(0.1 * len(dataset))  # 10% for testing
    # Split the dataset
    train_dataset, test_dataset, val_dataset = random_split(dataset, [train_size + len(dataset)-(train_size+test_size+val_size), 
                                                                    test_size, val_size])


    # Define CBOW model
    class CBOWModel(nn.Module):
        def __init__(self, vocab_size, embed_size, hidden_units, context_window):
            super(CBOWModel, self).__init__()
            self.embed_size = embed_size
            self.hidden_units = hidden_units
            self.context_window = context_window
            self.embeddings = nn.Embedding(vocab_size, embed_size) # [batch, context_window, embed_size]
            self.linear_stack = nn.Sequential(
                nn.Linear(embed_size*context_window, hidden_units), # [batch, hidden_units]
                nn.ReLU(),
                nn.Linear(hidden_units, vocab_size) # [batch_size, vocab_size]
            )

        def forward(self, context):
            embeddings = self.embeddings(context) # [batch, context_window, embed_size]
            logits = self.linear_stack(embeddings.view(-1, self.embed_size * self.context_window)) # [batch, vocab_size]
            return logits
        

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=256,       # Number of samples per batch
        shuffle=True,       # Shuffle training data
        num_workers=0,      # Parallel data loading (set to 0 if issues arise)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=256,       # Batch size for testing (can be different)
        shuffle=False,      # No need to shuffle test data
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,       # Batch size for testing (can be different)
        shuffle=False,      # No need to shuffle test data
        num_workers=0,
    )


    # Hyperparameters
    if lang=='en':
        vocab_size = 28
    elif lang=='fr':
        vocab_size = 39+2
    elif lang=='de':
        vocab_size = 29+2
    elif lang=='es':
        vocab_size = 33+2
    elif lang=='it':
        vocab_size = 32+2
    embed_size_list = [2, 4, 8]
    # hidden_units_list = [256, 128, 64]
    hidden_units_list = [512, 256, 128]
    
    # Training loop
    try:
        df = pd.read_csv('_'.join(['cbow', 'model', str(context_window), lang])+'.csv')
        print('Found existing file...')
    except:
        df = pd.DataFrame({'embed_size':[], 'hidden_units':[], 'learning_rate':[],
            'epoch':[], 'training_loss':[], 'val_loss':[]})
    
    for embed_size, hidden_units in zip(embed_size_list, hidden_units_list):
        # Initialize CBOW model
        learning_rate = 0.5
        cbow_model = CBOWModel(vocab_size, embed_size, hidden_units, context_window)
        print(cbow_model)
        optimizer = optim.SGD(cbow_model.parameters(), lr=learning_rate)
        optimizer.zero_grad()
        loss_criterion = nn.CrossEntropyLoss()

        # T_load_total = 0
        # T_forward_total = 0
        # T_loss_total = 0
        # T_backward_total = 0
        # T_optimizer_total = 0
        # epoch_time = 0
        # Training loop
        epochs = 60
        loss_last_epoch = 10
        for epoch in range(epochs):
            if (epoch>20) and (epoch<40):
                learning_rate=0.25
            elif (epoch>40):
                learning_rate=0.1
            
            total_training_loss = 0
            start_epoch = time.time()
            for itr, (Xs, Ys) in enumerate(train_loader):
                # Xs, Ys = Xs, Ys
                # T_load_total += time.time() - start_epoch

                # start = time.time()
                pred = cbow_model(Xs)
                # T_forward_total += time.time() - start

                # start = time.time()
                loss = loss_criterion(pred, Ys)
                # T_loss_total += time.time() - start

                # start = time.time()
                loss.backward()
                # T_backward_total += time.time() - start

                # start = time.time()
                optimizer.step()
                optimizer.zero_grad()
                # T_optimizer_total += time.time() - start

                # epoch_time += time.time() - start_epoch
                # start_epoch = time.time()
                total_training_loss += loss.item()
            loss_current_epoch = total_training_loss/itr
            print(f"Epoch {epoch + 1}, Avg. loss: {loss_current_epoch:.4f}, lr: {learning_rate:.4f}")
            # if (loss_last_epoch-loss_current_epoch)/loss_last_epoch<0.01:
            #     learning_rate *= 0.5
            loss_last_epoch = loss_current_epoch
            
            total_val_loss = 0
            for itr, (Xs, Ys) in enumerate(val_loader):
                pred = cbow_model(Xs)
                loss = loss_criterion(pred, Ys)
                total_val_loss += loss.item()
            print(f"Epoch {epoch + 1}, Validation loss: {total_val_loss/itr:.4f}")

            new_df = pd.DataFrame({'embed_size':[embed_size], 'hidden_units':[hidden_units], 'learning_rate':[learning_rate],
            'epoch':[epoch], 'training_loss':[loss_current_epoch], 'val_loss':[total_val_loss/itr]})
            df = pd.concat([df, new_df])
            
        torch.save(cbow_model.embeddings.weight.data, '_'.join([str(embed_size), str(hidden_units), \
                            str(context_window), lang, "embeddings.pt"]))
        # Save
        torch.save(cbow_model.state_dict(),  '_'.join([str(embed_size), str(hidden_units), \
                            str(context_window), lang, "model.pth"]))
        # print(f"Total epoch time: {epoch_time/epochs:.2f} seconds")
        # print(f"Data loading: {T_load_total/epochs:.2f} seconds ({T_load_total/epoch_time*100:.1f}%)")
        # print(f"Forward pass: {T_forward_total/epochs:.2f} seconds ({T_forward_total/epoch_time*100:.1f}%)")
        # print(f"Loss computation: {T_loss_total/epochs:.2f} seconds ({T_loss_total/epoch_time*100:.1f}%)")
        # print(f"Backward pass: {T_backward_total/epochs:.2f} seconds ({T_backward_total/epoch_time*100:.1f}%)")
        # print(f"Optimizer step: {T_optimizer_total/epochs:.2f} seconds ({T_optimizer_total/epoch_time*100:.1f}%)")
    df = pd.DataFrame(df)
    df.to_csv('_'.join(['cbow', 'model', str(context_window), lang])+'.csv', index=False)


if __name__ == "__main__":
    with keep.running():
        for lang in ['en', 'it', 'es', 'fr', 'de']:
            embedding(lang)