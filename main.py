
from src.data_loader import load_data, inspect_data
from src.exploration import analyze_data
from src.model import train_and_evaluate


def main():
    print("Starting MMA Fighter Style Analyzer...")

    # Load dataset
    fighters = load_data()

    # Inspect dataset
    inspect_data(fighters)

    # Perform exploratory data analysis
    analyze_data(fighters)

    # Train and evaluate the style classifier
    train_and_evaluate(fighters)


if __name__ == "__main__":
    main()
