import torch
import torch.nn as nn

class MiniLLM(nn.Module):
    def __init__(self, vocab_size, hidden_size=128, num_layers=2):
        super(MiniLLM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden):
        # x shape: (batch_size, seq_len)
        embed = self.embedding(x)
        out, hidden = self.lstm(embed, hidden)
        # reshape output to (batch_size * seq_len, hidden_size) for the linear layer
        out = out.reshape(-1, self.hidden_size)
        out = self.fc(out)
        return out, hidden

    def init_hidden(self, batch_size):
        return (torch.zeros(self.num_layers, batch_size, self.hidden_size),
                torch.zeros(self.num_layers, batch_size, self.hidden_size))