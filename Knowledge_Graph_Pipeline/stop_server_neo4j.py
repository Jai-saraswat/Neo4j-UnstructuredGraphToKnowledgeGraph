import os
import subprocess
from dotenv import load_dotenv


# ============================================================
# Load environment variables
# ============================================================

load_dotenv()


# PID file created by start_server_neo4j.py
PID_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "neo4j_process.pid"
)


# ============================================================
# Stop Neo4j
# ============================================================

def stop_neo4j():

    # --------------------------------------------------------
    # No PID file
    # --------------------------------------------------------

    if not os.path.exists(PID_FILE):
        print("No Neo4j process started by this program was found.")
        return

    # --------------------------------------------------------
    # Read PID
    # --------------------------------------------------------

    try:
        with open(PID_FILE, "r") as file:
            pid = int(file.read().strip())

    except (ValueError, OSError):
        print("Invalid Neo4j PID file.")

        try:
            os.remove(PID_FILE)
        except OSError:
            pass

        return

    print(f"Stopping Neo4j process tree (PID: {pid})...")

    # --------------------------------------------------------
    # Windows:
    #
    # /T = terminate the entire process tree
    # /F = force termination
    #
    # This is important because neo4j.bat console can spawn
    # the actual Neo4j Java process.
    # --------------------------------------------------------

    result = subprocess.run(
        [
            "taskkill",
            "/PID",
            str(pid),
            "/T",
            "/F"
        ],
        capture_output=True,
        text=True
    )

    # --------------------------------------------------------
    # Remove PID file regardless of successful termination.
    # --------------------------------------------------------

    try:
        os.remove(PID_FILE)
    except OSError:
        pass

    # --------------------------------------------------------
    # Report result
    # --------------------------------------------------------

    if result.returncode == 0:

        print("Neo4j stopped successfully.")

    else:

        print("Neo4j process could not be stopped.")

        if result.stdout.strip():
            print(result.stdout.strip())

        if result.stderr.strip():
            print(result.stderr.strip())


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    stop_neo4j()