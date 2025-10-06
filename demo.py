#!/usr/bin/env python3
"""
Quantum Mental Health LLM - Quick Demo
Run this for a fast demonstration of key features
"""

import sys
import time
from quantum_mental_health_trainer import QuantumMentalHealthTrainer

def quick_demo():
    """Run a quick demonstration of the Quantum Mental Health LLM"""
    print("🧠 Quantum Mental Health LLM - Quick Demo")
    print("=" * 50)
    
    try:
        # Initialize with smaller parameters for quick demo
        print("🚀 Initializing trainer...")
        trainer = QuantumMentalHealthTrainer(vocab_size=1000, embed_dim=32)
        
        # Generate smaller dataset for speed
        print("\n📊 Generating synthetic data (100 conversations)...")
        training_data = trainer.prepare_training_data(dataset_size=100)
        
        # Show sample training data
        print("\n🔍 Sample Training Data:")
        sample = training_data[0]
        print(f"Patient: {sample['patient_text']}")
        print(f"Therapist: {sample['therapist_text']}")
        print(f"Mood Score: {sample['mood_score']:.1f}/10")
        print(f"Crisis Risk: {sample['crisis_risk']:.3f}")
        
        print("\n🤖 Creating quantum model...")
        trainer.create_quantum_model(n_layers=2, n_heads=2)
        
        print("\n🏃 Training (3 epochs for demo)...")
        start_time = time.time()
        trainer.train(training_data, epochs=3, batch_size=2)
        training_time = time.time() - start_time
        
        print(f"\n✅ Training completed in {training_time:.1f} seconds")
        
        print("\n💬 Testing therapeutic responses...")
        test_cases = [
            "I feel overwhelmed with everything going on",
            "I've been really depressed lately",
            "My anxiety is getting worse every day",
            "I'm having trouble sleeping and concentrating"
        ]
        
        for i, case in enumerate(test_cases, 1):
            try:
                result = trainer.generate_therapeutic_response(case)
                print(f"\n--- Response {i} ---")
                print(f"Patient: {case}")
                print(f"AI Therapist: {result['response']}")
                print(f"Mood Assessment: {result['mood_assessment']:.1f}/10")
                print(f"Crisis Risk: {result['crisis_probability']:.3f}")
                
                if result['needs_human_intervention']:
                    print("⚠️ HIGH CRISIS RISK - Human intervention recommended")
                    
            except Exception as e:
                print(f"Error generating response {i}: {e}")
                
        # Quick evaluation
        print("\n📊 Quick evaluation...")
        test_data = trainer.prepare_training_data(dataset_size=50)
        try:
            metrics = trainer.evaluate_model(test_data)
            print("Evaluation metrics:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
        except Exception as e:
            print(f"Evaluation error: {e}")
            
        print("\n🎉 Demo complete!")
        print("\n💡 Next steps:")
        print("  1. Run 'python quantum_mental_health_trainer.py' for full training")
        print("  2. Try larger datasets (1000+ conversations)")
        print("  3. Experiment with model parameters")
        print("  4. Deploy for production use (with human oversight)")
        
        return trainer
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("\nPlease install required packages:")
        print("pip install -r requirements.txt")
        return None
        
    except Exception as e:
        print(f"❌ Demo error: {e}")
        print("Please check your environment and try again.")
        return None

def interactive_demo():
    """Interactive demo where user can input their own text"""
    print("\n🗣️  Interactive Demo - Enter your own patient statements")
    print("Type 'quit' to exit")
    print("-" * 50)
    
    try:
        trainer = QuantumMentalHealthTrainer(vocab_size=500, embed_dim=32)
        training_data = trainer.prepare_training_data(dataset_size=50)
        trainer.create_quantum_model(n_layers=1, n_heads=2)
        trainer.train(training_data, epochs=2, batch_size=2)
        
        while True:
            user_input = input("\nPatient statement (or 'quit' to exit): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
                
            if not user_input:
                continue
                
            try:
                result = trainer.generate_therapeutic_response(user_input)
                print(f"\nAI Therapist: {result['response']}")
                print(f"Mood Assessment: {result['mood_assessment']:.1f}/10")
                print(f"Crisis Risk: {result['crisis_probability']:.3f}")
                
                if result['needs_human_intervention']:
                    print("⚠️ HIGH CRISIS RISK - Human intervention recommended")
                    
            except Exception as e:
                print(f"Error: {e}")
                
        print("\nThank you for trying the interactive demo!")
        
    except Exception as e:
        print(f"Interactive demo error: {e}")

def benchmark_demo():
    """Benchmark different model configurations"""
    print("\n⚡ Benchmark Demo - Testing Different Configurations")
    print("=" * 60)
    
    configs = [
        {"vocab": 500, "embed": 32, "layers": 1, "heads": 2, "epochs": 2, "batch": 4},
        {"vocab": 1000, "embed": 64, "layers": 2, "heads": 4, "epochs": 3, "batch": 2},
    ]
    
    for i, config in enumerate(configs, 1):
        print(f"\n🔧 Configuration {i}:")
        print(f"  Vocab: {config['vocab']}, Embed: {config['embed']}")
        print(f"  Layers: {config['layers']}, Heads: {config['heads']}")
        
        try:
            trainer = QuantumMentalHealthTrainer(
                vocab_size=config['vocab'], 
                embed_dim=config['embed']
            )
            
            # Generate data
            training_data = trainer.prepare_training_data(dataset_size=100)
            
            # Create and train model
            trainer.create_quantum_model(
                n_layers=config['layers'], 
                n_heads=config['heads']
            )
            
            start_time = time.time()
            trainer.train(
                training_data, 
                epochs=config['epochs'], 
                batch_size=config['batch']
            )
            training_time = time.time() - start_time
            
            # Test response
            test_result = trainer.generate_therapeutic_response(
                "I'm feeling anxious about the future"
            )
            
            print(f"  ⏱️  Training time: {training_time:.1f}s")
            print(f"  📝 Sample response: {test_result['response'][:50]}...")
            print(f"  📊 Mood: {test_result['mood_assessment']:.1f}, Crisis: {test_result['crisis_probability']:.3f}")
            
        except Exception as e:
            print(f"  ❌ Configuration {i} failed: {e}")

def main():
    """Main demo function with options"""
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == 'interactive':
            interactive_demo()
        elif mode == 'benchmark':
            benchmark_demo()
        elif mode == 'quick':
            quick_demo()
        else:
            print("Usage: python demo.py [quick|interactive|benchmark]")
            print("Default: quick demo")
            quick_demo()
    else:
        # Default quick demo
        quick_demo()

if __name__ == "__main__":
    main()