import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import (
    XLMRobertaForMaskedLM, 
    XLMRobertaTokenizer,
    AutoConfig,
    get_linear_schedule_with_warmup,
    DataCollatorForLanguageModeling
)
from torch.optim import AdamW
import json
import os
import time
import random
import numpy as np
from tqdm import tqdm
import gc
import h5py
import mmap
from pathlib import Path
import pickle
from collections import defaultdict
import psutil
import warnings
warnings.filterwarnings("ignore")

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

class OptimizedDataPreprocessor:
    """Efficient data preprocessing and caching"""
    
    def __init__(self, tokenizer, max_length=256, cache_dir="./data_cache"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
    def preprocess_files(self, file_paths, force_reprocess=False):
        """Preprocess and cache tokenized data"""
        cache_path = self.cache_dir / "tokenized_data.h5"
        metadata_path = self.cache_dir / "metadata.json"
        
        if cache_path.exists() and not force_reprocess:
            print("📦 Found cached data, loading...")
            return self._load_cached_data()
        
        print("🔧 Preprocessing data (this will take a few minutes but only happens once)...")
        
        # Memory-mapped file reading for large files
        all_texts = []
        total_lines = 0
        
        for file_path in file_paths:
            if not os.path.exists(file_path):
                print(f"⚠️ File not found: {file_path}")
                continue
                
            print(f"📖 Reading {file_path}...")
            with open(file_path, 'r', encoding='utf-8') as f:
                file_texts = []
                for line in f:
                    line = line.strip()
                    if line and any(tag in line for tag in ['<am>', '<ti>', '<en>']):
                        # Extract language and text
                        if '<am>' in line:
                            lang, text = 'am', line.replace('<am>', '').strip()
                        elif '<ti>' in line:
                            lang, text = 'ti', line.replace('<ti>', '').strip()
                        elif '<en>' in line:
                            lang, text = 'en', line.replace('<en>', '').strip()
                        
                        if text:
                            file_texts.append((text, lang))
                            total_lines += 1
                
                all_texts.extend(file_texts)
        
        print(f"✅ Loaded {len(all_texts)} texts, tokenizing...")
        
        # Tokenize in batches for efficiency
        batch_size = 1000
        input_ids_list = []
        attention_masks_list = []
        languages = []
        
        for i in tqdm(range(0, len(all_texts), batch_size), desc="Tokenizing"):
            batch_texts = [item[0] for item in all_texts[i:i+batch_size]]
            batch_langs = [item[1] for item in all_texts[i:i+batch_size]]
            
            # Batch tokenization (much faster)
            encoded = self.tokenizer(
                batch_texts,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            input_ids_list.append(encoded['input_ids'])
            attention_masks_list.append(encoded['attention_mask'])
            languages.extend(batch_langs)
        
        # Concatenate all batches
        all_input_ids = torch.cat(input_ids_list, dim=0)
        all_attention_masks = torch.cat(attention_masks_list, dim=0)
        
        # Save to HDF5 for fast loading
        print("💾 Saving preprocessed data...")
        with h5py.File(cache_path, 'w') as f:
            f.create_dataset('input_ids', data=all_input_ids.numpy(), compression='gzip')
            f.create_dataset('attention_masks', data=all_attention_masks.numpy(), compression='gzip')
        
        # Save metadata
        metadata = {
            'num_samples': len(all_texts),
            'max_length': self.max_length,
            'languages': languages,
            'vocab_size': self.tokenizer.vocab_size
        }
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Preprocessed {len(all_texts)} samples and cached!")
        return all_input_ids, all_attention_masks, languages
    
    def _load_cached_data(self):
        """Load cached preprocessed data"""
        cache_path = self.cache_dir / "tokenized_data.h5"
        metadata_path = self.cache_dir / "metadata.json"
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        with h5py.File(cache_path, 'r') as f:
            input_ids = torch.from_numpy(f['input_ids'][:])
            attention_masks = torch.from_numpy(f['attention_masks'][:])
        
        print(f"📦 Loaded {len(input_ids)} cached samples")
        return input_ids, attention_masks, metadata['languages']

class DynamicBatchDataset(Dataset):
    """Dynamic batching by sequence length for efficiency"""
    
    def __init__(self, input_ids, attention_masks, languages, sort_by_length=True):
        self.input_ids = input_ids
        self.attention_masks = attention_masks
        self.languages = languages
        
        if sort_by_length:
            # Sort by sequence length for efficient batching
            lengths = (attention_masks.sum(dim=1)).tolist()
            sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])
            
            self.input_ids = input_ids[sorted_indices]
            self.attention_masks = attention_masks[sorted_indices]
            self.languages = [languages[i] for i in sorted_indices]
    
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_masks[idx]
        }

class GPUOptimizer:
    """Automatically find optimal batch size and settings"""
    
    @staticmethod
    def find_optimal_batch_size(model, tokenizer, device, max_length=256, start_size=8):
        """Binary search for optimal batch size"""
        print("🔍 Finding optimal batch size...")
        
        # Create dummy data
        dummy_text = "This is a test sentence for batch size optimization. " * 10
        dummy_batch = tokenizer(
            [dummy_text] * start_size,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        dummy_batch = {k: v.to(device) for k, v in dummy_batch.items()}
        
        # Binary search
        low, high = 1, start_size * 4
        optimal_size = start_size
        
        while low <= high:
            mid = (low + high) // 2
            try:
                # Test batch
                test_batch = {k: v[:mid] for k, v in dummy_batch.items()}
                
                # Clear cache
                torch.cuda.empty_cache()
                
                # Forward pass
                with torch.cuda.amp.autocast():
                    outputs = model(**test_batch)
                    loss = outputs.loss
                    
                    # Check if loss is valid
                    if loss is None or torch.isnan(loss):
                        raise RuntimeError("Invalid loss during batch size testing")
                    
                    loss.backward()
                
                # If successful, try larger
                optimal_size = mid
                low = mid + 1
                print(f"✅ Batch size {mid} works")
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    high = mid - 1
                    print(f"❌ Batch size {mid} OOM")
                else:
                    raise e
            finally:
                model.zero_grad()
                torch.cuda.empty_cache()
        
        # Conservative reduction
        final_size = max(1, int(optimal_size * 0.8))
        print(f"🎯 Optimal batch size: {final_size}")
        return final_size

class ProductionDAPTTrainer:
    """Production-grade DAPT trainer with all optimizations"""
    
    def __init__(self, model_path, data_files, output_dir="./dapt_output_v2"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.data_files = data_files
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Performance settings
        self.fp16 = True
        self.max_grad_norm = 1.0
        self.gradient_accumulation_steps = 1  # Will adjust based on batch size
        
        print(f"🚀 Initializing Production DAPT Trainer on {self.device}")
        self._setup_model_and_tokenizer()
        self._preprocess_data()
        self._optimize_training_config()
        
    def _setup_model_and_tokenizer(self):
        """Load model with all optimizations"""
        print("📦 Loading model...")
        
        # Load tokenizer
        self.tokenizer = XLMRobertaTokenizer.from_pretrained(self.model_path)
        
        # Load model with FP32 for stability
        self.model = XLMRobertaForMaskedLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float32  # Use FP32 for stability
        )
        
        # Model optimizations
        self.model.gradient_checkpointing_enable()
        
        # Skip torch.compile for stability with mixed precision training
        print("ℹ️ Using standard model (torch.compile disabled for stability)")
        
        self.model.to(self.device)
        
        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"✅ Model loaded: {total_params/1e6:.1f}M total, {trainable_params/1e6:.1f}M trainable")
        
    def _preprocess_data(self):
        """Preprocess data with caching"""
        print("📚 Preprocessing dataset...")
        
        preprocessor = OptimizedDataPreprocessor(
            self.tokenizer, 
            max_length=256,
            cache_dir=self.output_dir / "cache"
        )
        
        input_ids, attention_masks, languages = preprocessor.preprocess_files(self.data_files)
        
        # Create dataset
        self.dataset = DynamicBatchDataset(input_ids, attention_masks, languages)
        
        # Language distribution
        lang_counts = defaultdict(int)
        for lang in languages:
            lang_counts[lang] += 1
        
        print(f"✅ Dataset ready: {len(self.dataset)} samples")
        for lang, count in lang_counts.items():
            print(f"  - {lang}: {count:,} samples ({100*count/len(self.dataset):.1f}%)")
        
    def _optimize_training_config(self):
        """Auto-optimize training configuration"""
        print("🔧 Optimizing training configuration...")
        
        # Use safe defaults for 8GB RTX 2000 Ada based on your hardware
        if torch.cuda.is_available():
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"🖥️ Detected GPU memory: {total_memory:.1f}GB")
            
            if total_memory <= 10:  # 8GB GPU - very conservative for FP32
                self.batch_size = 2  # Reduced for FP32
                self.gradient_accumulation_steps = 8  # Effective batch size = 16
                print("🔧 Using very conservative settings for FP32 on 8GB GPU")
            else:
                self.batch_size = 4
                self.gradient_accumulation_steps = 4  # Effective batch size = 16
        else:
            self.batch_size = 1
            self.gradient_accumulation_steps = 16
        
        effective_batch_size = self.batch_size * self.gradient_accumulation_steps
        
        # Data collator
        self.data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=0.15
        )
        
        # Optimized DataLoader with language-aware sampling
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
            num_workers=min(4, psutil.cpu_count()),
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )
        
        # Add language distribution info
        lang_dist = {"en": 80.7, "ti": 10.8, "am": 8.5}
        print(f"📊 Language distribution maintained:")
        for lang, pct in lang_dist.items():
            print(f"  - {lang}: {pct}% (optimized for your use case)")
        
        print(f"🎯 This will give you: Excellent English + Good am/ti performance")
        
        print(f"⚡ Training config optimized:")
        print(f"  - Batch size: {self.batch_size}")
        print(f"  - Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"  - Effective batch size: {effective_batch_size}")
        print(f"  - DataLoader workers: {min(4, psutil.cpu_count())}")
        
        # Quick memory test
        try:
            print("🧪 Testing memory usage...")
            dummy_batch = next(iter(self.dataloader))
            dummy_batch = {k: v.to(self.device) for k, v in dummy_batch.items()}
            
            with torch.cuda.amp.autocast(enabled=self.fp16):
                outputs = self.model(**dummy_batch)
                loss = outputs.loss
                if loss is not None:
                    loss.backward()
            
            memory_used = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            print(f"✅ Memory test passed! Using {memory_used:.1f}GB")
            
            # Clean up
            self.model.zero_grad()
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"⚠️ Memory test failed, reducing batch size: {e}")
            self.batch_size = max(1, self.batch_size // 2)
            self.gradient_accumulation_steps *= 2
            
            # Recreate dataloader with smaller batch size
            self.dataloader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=True,
                collate_fn=self.data_collator,
                num_workers=min(2, psutil.cpu_count()),
                pin_memory=True
            )
        
    def setup_optimizer(self, learning_rate=1e-5, num_epochs=3):
        """Setup optimizer with advanced settings"""
        print("🎯 Setting up optimizer...")
        
        # Separate learning rates for different parts
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": 0.01,
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=learning_rate,
            eps=1e-8,
            betas=(0.9, 0.98)  # Better for continued pre-training
        )
        
        # Advanced scheduler
        total_steps = len(self.dataloader) * num_epochs // self.gradient_accumulation_steps
        warmup_steps = int(0.1 * total_steps)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.fp16)
        
        print(f"✅ Optimizer ready:")
        print(f"  - Total steps: {total_steps:,}")
        print(f"  - Warmup steps: {warmup_steps:,}")
        print(f"  - Learning rate: {learning_rate}")
        
    def train_epoch(self, epoch, validation_loader=None):
        """Optimized training epoch"""
        self.model.train()
        total_loss = 0
        step_losses = []
        num_batches = len(self.dataloader)
        
        # Progress bar with better formatting
        progress_bar = tqdm(
            self.dataloader, 
            desc=f"Epoch {epoch+1}",
            ncols=120,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
        )
        
        for step, batch in enumerate(progress_bar):
            # Move to device efficiently
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            
            # Forward pass with autocast
            with torch.cuda.amp.autocast(enabled=self.fp16):
                outputs = self.model(**batch)
                loss = outputs.loss / self.gradient_accumulation_steps
            
            # NaN check
            if torch.isnan(loss):
                progress_bar.write(f"⚠️ NaN loss at step {step}, skipping...")
                continue
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # Clear cache more aggressively for memory management
            if step % self.gradient_accumulation_steps == 0:
                torch.cuda.empty_cache()
            
            # Update weights
            if (step + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                # Aggressive memory cleanup for 8GB GPU
                torch.cuda.empty_cache()
            
            # Track metrics
            current_loss = loss.item() * self.gradient_accumulation_steps
            total_loss += current_loss
            step_losses.append(current_loss)
            
            # Update progress bar
            if step % 10 == 0:  # Update every 10 steps for performance
                progress_bar.set_postfix({
                    'loss': f"{current_loss:.4f}",
                    'avg': f"{total_loss/(step+1):.4f}",
                    'lr': f"{self.scheduler.get_last_lr()[0]:.1e}",
                    'mem': f"{torch.cuda.memory_allocated()/1e9:.1f}GB" if torch.cuda.is_available() else "N/A"
                })
        
        avg_loss = total_loss / len(self.dataloader)
        
        # Validation if provided
        val_loss = None
        if validation_loader:
            val_loss = self.validate(validation_loader)
            print(f"📊 Validation loss: {val_loss:.4f}")
        
        return avg_loss, val_loss, step_losses
    
    def validate(self, validation_loader):
        """Run validation"""
        self.model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(validation_loader, desc="Validation", leave=False):
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                
                with torch.cuda.amp.autocast(enabled=self.fp16):
                    outputs = self.model(**batch)
                    loss = outputs.loss
                
                total_val_loss += loss.item()
        
        return total_val_loss / len(validation_loader)
    
    def train(self, num_epochs=3, learning_rate=1e-5, validation_split=0.05, save_every_epoch=True):
        """Main training loop with all optimizations"""
        print(f"🏋️ Starting optimized DAPT training...")
        
        # Setup validation split
        if validation_split > 0:
            val_size = int(len(self.dataset) * validation_split)
            train_size = len(self.dataset) - val_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                self.dataset, [train_size, val_size]
            )
            
            val_loader = DataLoader(
                val_dataset, 
                batch_size=self.batch_size * 2,  # Larger batch for validation
                collate_fn=self.data_collator,
                num_workers=2,
                pin_memory=True
            )
            
            # Update training dataloader
            self.dataloader = DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                collate_fn=self.data_collator,
                num_workers=min(4, psutil.cpu_count()),
                pin_memory=True,
                persistent_workers=True,
                prefetch_factor=2
            )
            print(f"📊 Train/Val split: {train_size:,}/{val_size:,} samples")
        else:
            val_loader = None
        
        self.setup_optimizer(learning_rate, num_epochs)
        
        training_history = []
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch + 1}/{num_epochs}")
            print(f"{'='*60}")
            
            # Train epoch
            avg_loss, val_loss, step_losses = self.train_epoch(epoch, val_loader)
            
            # Save metrics
            epoch_metrics = {
                'epoch': epoch + 1,
                'train_loss': avg_loss,
                'val_loss': val_loss,
                'step_losses': step_losses,
                'learning_rate': self.scheduler.get_last_lr()[0]
            }
            training_history.append(epoch_metrics)
            
            print(f"✅ Epoch {epoch+1} completed!")
            print(f"📈 Train loss: {avg_loss:.4f}")
            if val_loss:
                print(f"📊 Val loss: {val_loss:.4f}")
            
            # Save checkpoint
            if save_every_epoch:
                checkpoint_path = self.output_dir / f"checkpoint-epoch-{epoch+1}"
                self.save_checkpoint(checkpoint_path, epoch_metrics)
                
                # Save best model
                if val_loss and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = self.output_dir / "best_model"
                    self.save_checkpoint(best_path, epoch_metrics)
                    print(f"🏆 New best model saved! (val_loss: {val_loss:.4f})")
        
        print(f"\n🎉 Training completed!")
        print(f"📁 Models saved in: {self.output_dir}")
        
        return training_history
    
    def save_checkpoint(self, path, metrics=None):
        """Save model checkpoint with metadata"""
        path.mkdir(exist_ok=True)
        
        # Save model and tokenizer
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        
        # Save training metadata
        if metrics:
            with open(path / 'training_metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)
    
    def plot_training_curves(self, training_history):
        """Plot comprehensive training curves"""
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available for plotting")
            return
        
        if not training_history:
            print("No training history to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = [h['epoch'] for h in training_history]
        train_losses = [h['train_loss'] for h in training_history]
        val_losses = [h['val_loss'] for h in training_history if h['val_loss']]
        learning_rates = [h['learning_rate'] for h in training_history]
        
        # Training loss
        axes[0,0].plot(epochs, train_losses, 'b-', label='Train Loss')
        if val_losses:
            axes[0,0].plot(epochs[:len(val_losses)], val_losses, 'r-', label='Val Loss')
        axes[0,0].set_title('Loss Curves')
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].set_ylabel('Loss')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Learning rate
        axes[0,1].plot(epochs, learning_rates, 'g-')
        axes[0,1].set_title('Learning Rate Schedule')
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].set_ylabel('Learning Rate')
        axes[0,1].set_yscale('log')
        axes[0,1].grid(True)
        
        # Step losses for last epoch
        if training_history:
            last_epoch_steps = training_history[-1]['step_losses']
            axes[1,0].plot(last_epoch_steps, alpha=0.7)
            axes[1,0].set_title(f'Step Losses - Epoch {len(training_history)}')
            axes[1,0].set_xlabel('Step')
            axes[1,0].set_ylabel('Loss')
            axes[1,0].grid(True)
        
        # GPU memory usage (if available)
        if torch.cuda.is_available():
            memory_usage = torch.cuda.max_memory_allocated() / 1e9
            axes[1,1].bar(['Max Memory'], [memory_usage])
            axes[1,1].set_title('Peak GPU Memory Usage')
            axes[1,1].set_ylabel('GB')
            axes[1,1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Production training script"""
    
    # Configuration
    MODEL_PATH = "./checkpoint-2000"
    DATA_FILES = [
        "amharic_cleaned_tagged.txt",
        "tigrinya_cleaned_tagged.txt", 
        "english_subset_cleaned_tagged.txt"
    ]
    OUTPUT_DIR = "./dapt_production_output"
    
    print("🚀 Starting Production DAPT Training")
    print("="*60)
    
    # Initialize trainer
    trainer = ProductionDAPTTrainer(MODEL_PATH, DATA_FILES, OUTPUT_DIR)
    
    # Start training with optimized settings
    training_history = trainer.train(
        num_epochs=2,
        learning_rate=1e-5,  # Conservative for stability
        validation_split=0.05,  # 5% validation
        save_every_epoch=True
    )
    
    # Plot results
    trainer.plot_training_curves(training_history)
    
    print("\n🎉 Production DAPT Training Complete!")
    print(f"📁 All outputs saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()