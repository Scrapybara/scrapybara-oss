import os
import logging
from datetime import datetime, timezone
from scrapybara import Scrapybara
from scrapybara.client import UbuntuInstance
from scrapybara.tools import ComputerTool
from scrapybara.openai import OpenAI, UBUNTU_SYSTEM_PROMPT

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


def main():
    logger.info("Starting main function")
    logger.debug("Environment variables: API_KEY=%s, BASE_URL=%s", 
                 bool(os.getenv("SCRAPYBARA_API_KEY")), os.getenv("SCRAPYBARA_BASE_URL"))
    
    client = Scrapybara(
        api_key=os.getenv("SCRAPYBARA_API_KEY"),
        base_url=os.getenv("SCRAPYBARA_BASE_URL"),
    )
    logger.info("Scrapybara client initialized")
    logger.debug("Creating Ubuntu instance")
    instance = UbuntuInstance(
        id="test-instance",
        launch_time=datetime.now(timezone.utc),
        status="running",
        client=client._base_client,
    )
    logger.info("Ubuntu instance created: id=test-instance, status=running")
    client.instance = instance
    logger.debug("Instance attached to client")
    logger.info("Starting act operation with prompt: 'Go to the top link on Hacker News'")
    logger.debug("Model: OpenAI, Tools: [ComputerTool]")
    
    client.act(
        model=OpenAI(),
        tools=[
            # BashTool() and EditTool() are not currently supported
            ComputerTool(instance=instance),
        ],
        system=UBUNTU_SYSTEM_PROMPT,
        prompt="Go to the top link on Hacker News",
        on_step=lambda step: (logger.debug("Step completed: %s", step.text), print(step.text))[1],
    )
    logger.info("Act operation completed successfully")


if __name__ == "__main__":
    main()
