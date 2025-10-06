import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.primitives import Estimator
from qiskit_aer import AerSimulator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector
import matplotlib.pyplot as plt
from typing import List, Tuple
import math

class QuantumEmbedding(nn.Module):
    """Quantum circuit for embedding text tokens into quantum states"""

def __init__(self, vocab_size: int, embed_dim: int, n_qubits: int = 4):
    super().__init__()
    self.vocab_size = vocab_size
    self.embed_dim = embed_dim
    self.n_qubits = n_qubits
    
    # Classical embedding layer to reduce dimensionality
    self.classical_embed = nn.Embedding(vocab_size, n_qubits)
    
    # Quantum circuit parameters
    self.n_params = n_qubits * 3  # 3 rotation gates per qubit
    self.quantum_params = nn.Parameter(torch.randn(self.n_params) * 0.1)
    
    # Create quantum neural network
    self.qnn = self._create_quantum_network()
    
    # Output projection
    self.output_proj = nn.Linear(2**n_qubits, embed_dim)
    
def _create_quantum_network(self):
    """Create the quantum neural network circuit"""
    qc = QuantumCircuit(self.n_qubits)
    
    # Input parameters for data encoding
    input_params = [Parameter(f'input_{i}') for i in range(self.n_qubits)]
    
    # Trainable parameters for quantum gates
    theta_params = [Parameter(f'theta_{i}') for i in range(self.n_params)]
    
    # Data encoding layer
    for i, param in enumerate(input_params):
        qc.ry(param, i)
        
    # Variational quantum circuit layers
    param_idx = 0
    for layer in range(2):  # 2 layers of quantum gates
        # Rotation gates
        for i in range(self.n_qubits):
            qc.rx(theta_params[param_idx], i)
            qc.ry(theta_params[param_idx + 1], i)
            qc.rz(theta_params[param_idx + 2], i)
            param_idx += 3
            
        # Entangling gates
        for i in range(self.n_qubits - 1):
            qc.cx(i, i + 1)
        if self.n_qubits > 2:
            qc.cx(self.n_qubits - 1, 0)  # Circular entanglement
    
    # Observable (Pauli-Z measurements on all qubits)
    observables = []
    for i in range(self.n_qubits):
        pauli_str = ['I'] * self.n_qubits
        pauli_str[i] = 'Z'
        observables.append(SparsePauliOp(''.join(pauli_str)))
        
    # Add multi-qubit observables for entanglement features
    for i in range(self.n_qubits - 1):
        pauli_str = ['I'] * self.n_qubits
        pauli_str[i] = 'Z'
        pauli_str[i + 1] = 'Z'
        observables.append(SparsePauliOp(''.join(pauli_str)))
    
    # Create EstimatorQNN
    estimator = Estimator()
    qnn = EstimatorQNN(
        circuit=qc,
        observables=observables,
        input_params=input_params,
        weight_params=theta_params,
        estimator=estimator
    )
    
    return TorchConnector(qnn)

def forward(self, x):
    batch_size, seq_len = x.shape
    
    # Get classical embeddings for quantum encoding
    classical_embeds = self.classical_embed(x)  # [batch, seq, n_qubits]
    
    # Process each token through quantum circuit
    quantum_outputs = []
    for i in range(seq_len):
        token_embeds = classical_embeds[:, i, :]  # [batch, n_qubits]
        
        # Apply quantum neural network
        quantum_out = self.qnn(token_embeds)  # [batch, n_observables]
        quantum_outputs.append(quantum_out)
        
    # Stack and project to desired embedding dimension
    quantum_features = torch.stack(quantum_outputs, dim=1)  # [batch, seq, n_observables]
    embedded = self.output_proj(quantum_features)  # [batch, seq, embed_dim]
    
    return embedded

class QuantumAttention(nn.Module):
    """Quantum-inspired attention mechanism"""

def __init__(self, embed_dim: int, n_heads: int = 4, n_qubits: int = 4):
    super().__init__()
    self.embed_dim = embed_dim
    self.n_heads = n_heads
    self.head_dim = embed_dim // n_heads
    self.n_qubits = n_qubits
    
    # Classical attention components
    self.q_proj = nn.Linear(embed_dim, embed_dim)
    self.k_proj = nn.Linear(embed_dim, embed_dim)
    self.v_proj = nn.Linear(embed_dim, embed_dim)
    self.out_proj = nn.Linear(embed_dim, embed_dim)
    
    # Quantum enhancement for attention weights
    self.quantum_weight_enhancement = self._create_quantum_attention_circuit()
    
def _create_quantum_attention_circuit(self):
    """Create quantum circuit for enhancing attention weights"""
    qc = QuantumCircuit(self.n_qubits)
    
    # Parameters for quantum attention
    input_params = [Parameter(f'att_input_{i}') for i in range(self.n_qubits)]
    theta_params = [Parameter(f'att_theta_{i}') for i in range(self.n_qubits * 2)]
    
    # Encode attention weights
    for i, param in enumerate(input_params):
        qc.ry(param, i)
        
    # Quantum interference layer
    for i in range(self.n_qubits):
        qc.rx(theta_params[i], i)
        qc.ry(theta_params[i + self.n_qubits], i)
        
    # Entanglement for global attention context
    for i in range(self.n_qubits - 1):
        qc.cx(i, i + 1)
        
    # Observable
    observable = SparsePauliOp('Z' * self.n_qubits)
    
    estimator = Estimator()
    qnn = EstimatorQNN(
        circuit=qc,
        observables=[observable],
        input_params=input_params,
        weight_params=theta_params,
        estimator=estimator
    )
    
    return TorchConnector(qnn)

def forward(self, x):
    batch_size, seq_len, embed_dim = x.shape
    
    # Classical attention computation
    q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
    
    # Scaled dot-product attention
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    
    # Quantum enhancement of attention weights (simplified for demonstration)
    # In practice, you might apply quantum circuits to attention patterns
    enhanced_scores = scores  # Placeholder for quantum enhancement
    
    # Apply softmax and compute attention
    attention_weights = torch.softmax(enhanced_scores, dim=-1)
    attended = torch.matmul(attention_weights, v)
    
    # Reshape and project
    attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
    output = self.out_proj(attended)
    
    return output

class QuantumTransformerBlock(nn.Module):
    """Transformer block with quantum components"""

def __init__(self, embed_dim: int, n_heads: int = 4, ff_dim: int = None):
    super().__init__()
    if ff_dim is None:
        ff_dim = embed_dim * 4
        
    # Quantum attention
    self.attention = QuantumAttention(embed_dim, n_heads)
    
    # Classical feed-forward network
    self.ff = nn.Sequential(
        nn.Linear(embed_dim, ff_dim),
        nn.ReLU(),
        nn.Linear(ff_dim, embed_dim)
    )
    
    # Layer normalization
    self.ln1 = nn.LayerNorm(embed_dim)
    self.ln2 = nn.LayerNorm(embed_dim)
    
    # Dropout
    self.dropout = nn.Dropout(0.1)
    
def forward(self, x):
    # Self-attention with residual connection
    attended = self.attention(self.ln1(x))
    x = x + self.dropout(attended)
    
    # Feed-forward with residual connection
    ff_out = self.ff(self.ln2(x))
    x = x + self.dropout(ff_out)
    
    return x

class QuantumLanguageModel(nn.Module):
    """Complete quantum-enhanced language model"""

def __init__(self, vocab_size: int, embed_dim: int = 128, n_layers: int = 4, 
             n_heads: int = 4, max_seq_len: int = 512):
    super().__init__()
    self.vocab_size = vocab_size
    self.embed_dim = embed_dim
    self.max_seq_len = max_seq_len
    
    # Quantum embedding layer
    self.quantum_embedding = QuantumEmbedding(vocab_size, embed_dim)
    
    # Positional encoding
    self.pos_encoding = nn.Parameter(torch.randn(max_seq_len, embed_dim) * 0.1)
    
    # Transformer blocks with quantum attention
    self.transformer_blocks = nn.ModuleList([
        QuantumTransformerBlock(embed_dim, n_heads)
        for _ in range(n_layers)
    ])
    
    # Final layer norm and output projection
    self.ln_final = nn.LayerNorm(embed_dim)
    self.output_proj = nn.Linear(embed_dim, vocab_size)
    
    self.dropout = nn.Dropout(0.1)
    
def forward(self, x, targets=None):
    batch_size, seq_len = x.shape
    
    # Quantum embedding
    embedded = self.quantum_embedding(x)
    
    # Add positional encoding
    pos_enc = self.pos_encoding[:seq_len, :].unsqueeze(0)
    x = embedded + pos_enc
    x = self.dropout(x)
    
    # Pass through transformer blocks
    for block in self.transformer_blocks:
        x = block(x)
        
    # Final layer norm and output projection
    x = self.ln_final(x)
    logits = self.output_proj(x)
    
    # Calculate loss if targets provided
    loss = None
    if targets is not None:
        loss = nn.functional.cross_entropy(
            logits.view(-1, self.vocab_size),
            targets.view(-1)
        )
        
    return logits, loss

class QuantumLLMTrainer:
    """Trainer class for the quantum language model"""

def __init__(self, model, vocab_size, learning_rate=1e-3):
    self.model = model
    self.vocab_size = vocab_size
    self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=1000)
    
def create_sample_data(self, batch_size=8, seq_len=32, num_batches=100):
    """Create sample training data"""
    data = []
    for _ in range(num_batches):
        # Generate random sequences
        batch = torch.randint(0, self.vocab_size, (batch_size, seq_len))
        # Targets are shifted by one position
        targets = torch.cat([batch[:, 1:], torch.randint(0, self.vocab_size, (batch_size, 1))], dim=1)
        data.append((batch, targets))
    return data

def train_step(self, batch, targets):
    """Single training step"""
    self.optimizer.zero_grad()
    
    logits, loss = self.model(batch, targets)
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
    self.optimizer.step()
    self.scheduler.step()
    
    return loss.item()

def train(self, num_epochs=10, batch_size=4, seq_len=16):
    """Train the quantum language model"""
    print("Creating sample training data...")
    train_data = self.create_sample_data(batch_size, seq_len, num_batches=50)
    
    print(f"Training Quantum LLM for {num_epochs} epochs...")
    
    losses = []
    for epoch in range(num_epochs):
        epoch_losses = []
        
        for i, (batch, targets) in enumerate(train_data):
            try:
                loss = self.train_step(batch, targets)
                epoch_losses.append(loss)
                
                if i % 10 == 0:
                    print(f"Epoch {epoch+1}/{num_epochs}, Step {i+1}, Loss: {loss:.4f}")
                    
            except Exception as e:
                print(f"Error in training step: {e}")
                continue
        
        avg_loss = np.mean(epoch_losses) if epoch_losses else float('inf')
        losses.append(avg_loss)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
        
    return losses

def generate_text(self, prompt_ids, max_length=50, temperature=0.8):
    """Generate text using the trained model"""
    self.model.eval()
    
    with torch.no_grad():
        input_ids = prompt_ids.clone()
        
        for _ in range(max_length):
            # Get model predictions
            logits, _ = self.model(input_ids)
            
            # Get logits for the last token
            next_token_logits = logits[0, -1, :] / temperature
            
            # Sample next token
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
            
            # Keep sequence length manageable
            if input_ids.shape[1] > 64:
                input_ids = input_ids[:, -32:]
                
    return input_ids

def main():
    """Main function to demonstrate the Quantum LLM"""
print("🚀 Initializing Quantum Language Model…")

# Model configuration
vocab_size = 1000  # Small vocabulary for demonstration
embed_dim = 64     # Smaller embedding dimension
n_layers = 2       # Fewer layers for faster training
n_heads = 2        # Fewer attention heads

# Create model
model = QuantumLanguageModel(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    n_layers=n_layers,
    n_heads=n_heads
)

print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

# Create trainer
trainer = QuantumLLMTrainer(model, vocab_size, learning_rate=1e-3)

# Train the model
print("\n📚 Training the model...")
losses = trainer.train(num_epochs=5, batch_size=2, seq_len=8)

# Plot training losses
plt.figure(figsize=(10, 6))
plt.plot(losses)
plt.title('Quantum LLM Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

# Generate some text
print("\n✨ Generating text...")
prompt = torch.randint(0, vocab_size, (1, 5))  # Random prompt
generated = trainer.generate_text(prompt, max_length=20)

print(f"Prompt tokens: {prompt[0].tolist()}")
print(f"Generated tokens: {generated[0].tolist()}")

print("\n🎉 Quantum LLM demonstration complete!")

if __name__ == "__main__":
    main()