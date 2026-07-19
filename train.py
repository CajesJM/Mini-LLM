import torch
import torch.nn as nn
import torch.optim as optim
import os
from tokenizer import Tokenizer
from model import MiniLLM

with open('dataset/train.txt', 'r', encoding='utf-8') as f:
    text = f.read()

tokenizer = Tokenizer()
tokenizer.fit(text)
data = tokenizer.encode(text)
data = torch.tensor(data, dtype=torch.long)

# Hyperparameters
hidden_size = 128
num_layers = 2
learning_rate = 0.005
epochs = 200
seq_len = 512
batch_size = 1  

model = MiniLLM(tokenizer.vocab_size, hidden_size, num_layers)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

print("Starting Training...")
for epoch in range(epochs):
    hidden = model.init_hidden(batch_size)
    model.train()
    total_loss = 0
    
    for i in range(0, len(data) - seq_len, seq_len):
        input_seq = data[i:i+seq_len].unsqueeze(0)
        target_seq = data[i+1:i+seq_len+1].unsqueeze(0)
        
        hidden = tuple([h.data for h in hidden])
        
        output, hidden = model(input_seq, hidden)
        
        loss = criterion(output, target_seq.view(-1))
        total_loss += loss.item()
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}')

os.makedirs('checkpoint', exist_ok=True)
torch.save(model.state_dict(), 'checkpoint/mini-llm.pt')
print("Training Complete! Model saved to checkpoint/mini-llm.pt")