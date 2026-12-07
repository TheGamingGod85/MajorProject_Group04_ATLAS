import os
import time
import pytest
from major_browser_agent.computers import PlaywrightComputer
from dotenv import load_dotenv

load_dotenv()


@pytest.mark.skip(reason="Manual test requiring live Edge browser profile")
def test_viewport():
    print("Testing viewport bounds...")
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    profile = os.path.join(local_app_data, "Microsoft", "Edge", "User Data")

    computer = PlaywrightComputer(
        screen_size=(1440, 1080),
        initial_url="https://music.youtube.com/",
        user_data_dir=profile,
        channel="msedge",
    )

    with computer:
        # Give it a moment to load and settle
        time.sleep(5)
        state = computer.current_state()

        # Save screenshot
        with open("viewport_test.png", "wb") as f:
            f.write(state.screenshot)
        print(f"Saved viewport_test.png. Actual dimension: {computer.screen_size()}")


if __name__ == "__main__":
    test_viewport()
