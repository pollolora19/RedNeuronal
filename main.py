"""
Advanced Time Series Forecasting System
========================================
A comprehensive LSTM/GRU-based neural network system for financial time series prediction.

Author: [Your Name]
Date: December 2025
"""

import sys
import os
import argparse
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.loader import DatasetBuilder
from src.model.neural_net import create_lstm_model
from src.model.train import ModelTrainer
from src.model.predict import ForecastPredictor
from src.visualization.plot_training import visualize_training_metrics, plot_learning_curves_minimal
from src.visualization.plot_architecture import display_model_architecture, plot_model_complexity
from src.visualization.plot_activations import visualize_activations_comprehensive, analyze_dead_neurons

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Advanced Time Series Forecasting with LSTM/GRU Networks',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data parameters
    parser.add_argument('--window-size', type=int, default=40,
                       help='Lookback window size for sequences')
    parser.add_argument('--num-days', type=int, default=1200,
                       help='Number of days of historical data')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                       help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                       help='Test set ratio')
    parser.add_argument('--scaler', type=str, default='robust', choices=['standard', 'robust'],
                       help='Scaler type for normalization')
    parser.add_argument('--add-features', action='store_true', default=True,
                       help='Add engineered features')
    
    # Model parameters
    parser.add_argument('--architecture', type=str, default='hybrid',
                       choices=['hybrid', 'lstm', 'gru', 'dense'],
                       help='Neural network architecture')
    parser.add_argument('--bidirectional', action='store_true', default=True,
                       help='Use bidirectional LSTM/GRU')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Maximum number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Training batch size')
    parser.add_argument('--use-callbacks', action='store_true', default=True,
                       help='Use training callbacks (EarlyStopping, etc.)')
    parser.add_argument('--tensorboard', action='store_true', default=False,
                       help='Enable TensorBoard logging')
    
    # Execution modes
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training and load existing model')
    parser.add_argument('--model-path', type=str, default='models/checkpoints/forecaster_best.h5',
                       help='Path to saved model')
    parser.add_argument('--quick-mode', action='store_true',
                       help='Quick mode with reduced epochs for testing')
    
    return parser.parse_args()

def display_banner():
    """Display ASCII banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                      ║
    ║   █████╗ ██████╗ ██╗   ██╗ █████╗ ███╗   ██╗ ██████╗███████╗██████╗ ║
    ║  ██╔══██╗██╔══██╗██║   ██║██╔══██╗████╗  ██║██╔════╝██╔════╝██╔══██╗║
    ║  ███████║██║  ██║██║   ██║███████║██╔██╗ ██║██║     █████╗  ██║  ██║║
    ║  ██╔══██║██║  ██║╚██╗ ██╔╝██╔══██║██║╚██╗██║██║     ██╔══╝  ██║  ██║║
    ║  ██║  ██║██████╔╝ ╚████╔╝ ██║  ██║██║ ╚████║╚██████╗███████╗██████╔╝║
    ║  ╚═╝  ╚═╝╚═════╝   ╚═══╝  ╚═╝  ╚═╝╚═╝  ╚═══╝ ╚═════╝╚══════╝╚═════╝ ║
    ║                                                                      ║
    ║         TIME SERIES FORECASTING WITH DEEP LEARNING                  ║
    ║                  LSTM/GRU Hybrid Architecture                        ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """
    print(banner)

def main():
    """Main execution pipeline"""
    
    # Display banner
    display_banner()
    
    # Parse arguments
    args = parse_arguments()
    
    # Override settings for quick mode
    if args.quick_mode:
        logger.info("🚀 QUICK MODE ENABLED - Reducing parameters for fast execution")
        args.epochs = 10
        args.num_days = 400
        args.batch_size = 32
    
    # Log configuration
    logger.info("\n" + "="*80)
    logger.info("CONFIGURATION")
    logger.info("="*80)
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")
    logger.info("="*80 + "\n")
    
    try:
        # ==================== PHASE 1: DATA PREPARATION ====================
        logger.info("\n" + "█"*80)
        logger.info("PHASE 1: DATA PREPARATION & PREPROCESSING")
        logger.info("█"*80 + "\n")
        
        dataset_builder = DatasetBuilder(
            window_size=args.window_size,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            scaler_type=args.scaler,
            add_features=args.add_features,
            stride=1
        )
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test), transformer = \
            dataset_builder.prepare_dataset(num_days=args.num_days)
        
        logger.info(f"✓ Dataset prepared successfully")
        logger.info(f"  Feature count: {transformer.get_feature_count()}")
        
        # ==================== PHASE 2: MODEL CONSTRUCTION ====================
        logger.info("\n" + "█"*80)
        logger.info("PHASE 2: MODEL ARCHITECTURE & COMPILATION")
        logger.info("█"*80 + "\n")
        
        input_shape = (X_train.shape[1], 1) if args.add_features else (X_train.shape[1], 1)
        
        model = create_lstm_model(
            input_shape=input_shape,
            architecture=args.architecture,
            use_bidirectional=args.bidirectional
        )
        
        # Visualize architecture
        display_model_architecture(model, filename='outputs/model_architecture.png')
        plot_model_complexity(model)
        
        # ==================== PHASE 3: MODEL TRAINING ====================
        if not args.skip_training:
            logger.info("\n" + "█"*80)
            logger.info("PHASE 3: MODEL TRAINING & OPTIMIZATION")
            logger.info("█"*80 + "\n")
            
            trainer = ModelTrainer(model, model_name="forecaster")
            
            history = trainer.train_model(
                X_train, y_train,
                X_val, y_val,
                epochs=args.epochs,
                batch_size=args.batch_size,
                use_callbacks=args.use_callbacks,
                use_tensorboard=args.tensorboard,
                verbose=1
            )
            
            # Save final model
            trainer.save_model("models/final_forecaster.h5")
            
            # Visualize training
            logger.info("\n" + "─"*80)
            logger.info("Generating training visualizations...")
            logger.info("─"*80 + "\n")
            visualize_training_metrics(history, save_path='outputs/training_metrics.png')
            
        else:
            logger.info("\n⚠️  Skipping training - Loading existing model...")
            # Model will be reloaded in predictor
        
        # ==================== PHASE 4: MODEL EVALUATION ====================
        logger.info("\n" + "█"*80)
        logger.info("PHASE 4: MODEL EVALUATION & ANALYSIS")
        logger.info("█"*80 + "\n")
        
        # Use best checkpoint if available
        model_path = args.model_path if args.skip_training else "models/checkpoints/forecaster_best.h5"
        if not os.path.exists(model_path):
            model_path = "models/final_forecaster.h5"
        
        predictor = ForecastPredictor(model=model)
        
        # Evaluate on test set
        metrics, y_pred, y_true = predictor.evaluate_predictions(X_test, y_test, transformer)
        
        logger.info("\n📊 FINAL TEST SET PERFORMANCE:")
        logger.info("─"*80)
        for metric, value in metrics.items():
            logger.info(f"  {metric.upper()}: {value:.6f}")
        logger.info("─"*80 + "\n")
        
        # ==================== PHASE 5: PREDICTIONS & FORECASTING ====================
        logger.info("\n" + "█"*80)
        logger.info("PHASE 5: FUTURE PREDICTIONS & FORECASTING")
        logger.info("█"*80 + "\n")
        
        # Single-step prediction
        last_sequence = X_test[-1]
        next_prediction = predictor.predict_single(last_sequence, transformer)
        logger.info(f"📈 Next Value Prediction: {next_prediction:.6f}")
        
        # Multi-step forecast
        multi_step_horizon = 10
        logger.info(f"\n🔮 Generating {multi_step_horizon}-step ahead forecast...")
        future_forecast = predictor.predict_multi_step(last_sequence, multi_step_horizon, transformer)
        
        logger.info(f"\nFuture Forecast ({multi_step_horizon} steps):")
        for step, value in enumerate(future_forecast, 1):
            logger.info(f"  Step {step:2d}: {value:.6f}")
        
        # ==================== PHASE 6: ACTIVATION ANALYSIS ====================
        logger.info("\n" + "█"*80)
        logger.info("PHASE 6: NEURAL ACTIVATION ANALYSIS")
        logger.info("█"*80 + "\n")
        
        # Visualize activations
        sample_input = X_test[0]
        visualize_activations_comprehensive(model, sample_input, layer_index=0)
        
        # Analyze dead neurons
        analyze_dead_neurons(model, X_test[:100])
        
        # ==================== COMPLETION ====================
        logger.info("\n" + "█"*80)
        logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("█"*80)
        logger.info(f"""
Summary:
  ✓ Data samples processed: {len(X_train) + len(X_val) + len(X_test):,}
  ✓ Model architecture: {args.architecture.upper()}
  ✓ Training completed: {not args.skip_training}
  ✓ Test MAE: {metrics['mae']:.6f}
  ✓ Test RMSE: {metrics['rmse']:.6f}
  ✓ Next prediction: {next_prediction:.6f}
  
Output files:
  • Model: models/final_forecaster.h5
  • Best checkpoint: models/checkpoints/forecaster_best.h5
  • Architecture diagram: outputs/model_architecture.png
  • Training metrics: outputs/training_metrics.png
  • Log file: training_{datetime.now().strftime("%Y%m%d")}_*.log
        """)
        logger.info("█"*80 + "\n")
        
    except Exception as e:
        logger.error(f"\n❌ ERROR OCCURRED: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
