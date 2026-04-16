from pathlib import Path
from models.alpha import Alpha
# from inspector import InspectorSettings, ModelInspector


# CONFIG_PATH = Path(__file__).with_name("config.json")


# def main() -> None:
#     inspector = ModelInspector.from_config(
#         config_path=CONFIG_PATH,
#         settings=InspectorSettings(),
#     )
#     inspector.run()


# if __name__ == "__main__":
#     main()

#Alpha().instantiate_models()
print(Alpha().run_details(token="XRP"))
print(Alpha().run_details(token="BTC"))