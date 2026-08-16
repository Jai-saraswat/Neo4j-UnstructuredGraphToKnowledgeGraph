import os
import subprocess
import time

from dotenv import load_dotenv
from neo4j import GraphDatabase


# ============================================================
# Load environment variables
# ============================================================

load_dotenv()

NEO4J_HOME = os.getenv("NEO4J_HOME")
NEO4J_URI = os.getenv(
    "NEO4J_URI",
    "bolt://127.0.0.1:7687"
)
NEO4J_USERNAME = os.getenv(
    "NEO4J_USERNAME",
    "neo4j"
)
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# PID file used to remember the exact process started by us
PID_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "neo4j_process.pid"
)


# ============================================================
# Validate environment
# ============================================================

if not NEO4J_HOME:
    raise RuntimeError(
        "NEO4J_HOME is not set in your .env file."
    )

if not NEO4J_PASSWORD:
    raise RuntimeError(
        "NEO4J_PASSWORD is not set in your .env file."
    )


# ============================================================
# Neo4j executable
# ============================================================

neo4j_bat = os.path.join(
    NEO4J_HOME,
    "bin",
    "neo4j.bat"
)

if not os.path.isfile(neo4j_bat):
    raise FileNotFoundError(
        f"\nNeo4j executable was not found:\n"
        f"{neo4j_bat}\n\n"
        f"Check that NEO4J_HOME points to the actual "
        f"Neo4j DBMS directory."
    )


# ============================================================
# Check whether Neo4j is already running
# ============================================================

def is_neo4j_ready():

    driver = None

    try:
        driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(
                NEO4J_USERNAME,
                NEO4J_PASSWORD
            )
        )

        driver.verify_connectivity()

        return True

    except Exception:
        return False

    finally:
        if driver:
            driver.close()


# ============================================================
# Start Neo4j
# ============================================================

def start_neo4j():

    # --------------------------------------------------------
    # Already running
    # --------------------------------------------------------

    if is_neo4j_ready():

        print("Neo4j is already running.")

        # We did NOT start this instance, therefore return None.
        return None

    print("Starting Neo4j...")
    print(f"Neo4j home: {NEO4J_HOME}")
    print(f"Neo4j URI : {NEO4J_URI}")

    # --------------------------------------------------------
    # Start as console application
    #
    # "console" starts Neo4j directly and does not require
    # a Windows Neo4j service.
    # --------------------------------------------------------

    process = subprocess.Popen(
        [neo4j_bat, "console"],
        cwd=NEO4J_HOME,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
    )

    # --------------------------------------------------------
    # Save the exact PID
    # --------------------------------------------------------

    with open(PID_FILE, "w") as file:
        file.write(str(process.pid))

    print(f"Neo4j process PID: {process.pid}")

    # --------------------------------------------------------
    # Wait for Neo4j to become available
    # --------------------------------------------------------

    max_attempts = 60

    for attempt in range(1, max_attempts + 1):

        time.sleep(1)

        if is_neo4j_ready():

            print(
                f"\nNeo4j is ready "
                f"(after {attempt} seconds)."
            )

            return process

        print(
            f"Waiting for Neo4j... "
            f"({attempt}/{max_attempts})"
        )

    # --------------------------------------------------------
    # Neo4j failed to become ready
    # --------------------------------------------------------

    print("\nNeo4j failed to become ready.")

    try:
        process.terminate()
    except Exception:
        pass

    # Remove stale PID file
    if os.path.exists(PID_FILE):
        os.remove(PID_FILE)

    raise RuntimeError(
        "Neo4j did not become available within "
        f"{max_attempts} seconds."
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    process = start_neo4j()

    print("\nNeo4j startup completed.")

    if process:
        print(
            "This script started Neo4j. "
            f"PID = {process.pid}"
        )
    else:
        print(
            "Neo4j was already running; "
            "this script did not start it."
        )