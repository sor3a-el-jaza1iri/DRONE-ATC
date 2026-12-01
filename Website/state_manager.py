import time

class MissionManager:
    # --- State Constants ---
    STATE_IDLE = 0
    STATE_TAKEOFF = 1
    STATE_HOVER = 2
    STATE_NAVIGATE = 3
    STATE_LAND = 4
    STATE_DESCEND = 5
    STATE_SEARCH = 6

    def __init__(self):
        self.commands = []  
        self.current_command = None
        self.current_state = self.STATE_IDLE
        self.target_id = 0
        self.mission_finished = True

        # Thresholds
        self.Z_TAKEOFF_THRESHOLD = 0.9
        self.Z_COMMIT_THRESHOLD = 0.40
        self.Z_TOUCHDOWN_THRESHOLD = 0.06
        self.TOUCHDOWN_HOLD_S = 1.0 
        self.XY_ERROR_THRESHOLD = 0.06
        self.SETTLE_DURATION = 1.0  
        self.settle_start_time = None
        self.search_start_time = None
        self.touchdown_start_time = None
        
    def add_commands(self, new_commands):
        self.mission_finished = False
        self.commands.extend(new_commands)
        
    def get_current_command_type(self):
        if self.current_command:
            return self.current_command['type'].upper()
        return "NONE"

    def update(self, x, y, cam_z, prox_z, board_visible):
        # 1. Grab new command
        if self.current_command is None:
            if self.commands:
                self.current_command = self.commands.pop(0)
                self.touchdown_start_time = None   # a new command never inherits an old timer
                # Update target_id so Vision Class knows what to track
                if 'id' in self.current_command:
                    self.target_id = self.current_command['id']
                print(f"--- STARTING NEW COMMAND: {self.current_command['type']} ---")
            else:
                if board_visible and self.current_state == self.STATE_HOVER:
                    
                    if abs(x) > self.XY_ERROR_THRESHOLD or abs(y) > self.XY_ERROR_THRESHOLD:
                        return self.current_state, x, y, cam_z
                # no need for to for correcting position when in IDLE or SEARCH state
                return self.current_state, 0, 0, cam_z

        cmd_type = self.current_command['type']
        actual_z = cam_z # Default to camera Z

        # 2. TIMEOUT LOGIC
        if not board_visible:
            
            if self.current_state in [self.STATE_NAVIGATE, self.STATE_HOVER]:
                    self.current_state = self.STATE_SEARCH
            if self.search_start_time is None:
                self.search_start_time = time.time()
                print("LOST VISION: Starting timeout clock...")
            
            # If we've been blind for too long, FORCE LAND
            elif (time.time() - self.search_start_time) > 30.0: # 30 seconds
                print("CRITICAL: Vision lost for too long. Forcing Auto-Land!")
                self.current_command = {'type': 'land'}
                self.commands = [] # Clear the queue
                cmd_type = "land"  # Hijack the current execution cycle immediately
        else:
            self.search_start_time = None # Reset the clock if we see the board

        # 3. RUN COMMAND LOGIC
        if cmd_type == "takeoff":
            self.current_state = self.STATE_TAKEOFF
            x, y = 0, 0 # ignore any x/y errors during takeoff.

            if cam_z >= self.Z_TAKEOFF_THRESHOLD:
                print("Takeoff Success.")
                self.current_command = None
                self.current_state = self.STATE_HOVER

        elif cmd_type == "goto":
            if not board_visible:
                self.current_state = self.STATE_SEARCH
                self.settle_start_time = None
            else:
                self.current_state = self.STATE_NAVIGATE
                is_centered = abs(x) < self.XY_ERROR_THRESHOLD and abs(y) < self.XY_ERROR_THRESHOLD
                if is_centered:
                    if self.settle_start_time is None:
                        self.settle_start_time = time.time()
                    if (time.time() - self.settle_start_time) >= self.SETTLE_DURATION:
                        print(f"Stabilized over ID {self.target_id}.")
                        self.current_command = None 
                        self.current_state = self.STATE_HOVER
                        self.settle_start_time = None
                else:
                    self.settle_start_time = None

        elif cmd_type == "land":
            # PHASE 1: Decide which Z to trust
            print(f"still Landing:")
            if self.current_state == self.STATE_DESCEND and prox_z is not None:
                actual_z = prox_z
            else:
                actual_z = cam_z
            print(f"still Landing: {actual_z}")
            # PHASE 2: Logic Gates
            if actual_z > self.Z_COMMIT_THRESHOLD:
                if not board_visible:
                    self.current_state = self.STATE_SEARCH
                else:
                    self.current_state = self.STATE_LAND
            else:
                self.current_state = self.STATE_DESCEND
                x, y = 0, 0 # Commit: stop moving sideways

            # PHASE 3: Touchdown - the height must stay under the threshold for
            # TOUCHDOWN_HOLD_S in a row. Any reading above it restarts the clock.
            if actual_z <= self.Z_TOUCHDOWN_THRESHOLD:
                if self.touchdown_start_time is None:
                    self.touchdown_start_time = time.time()
                elif (time.time() - self.touchdown_start_time) >= self.TOUCHDOWN_HOLD_S:
                    print("Touchdown! Motors Disarming.")
                    self.current_command = None
                    self.current_state = self.STATE_IDLE
                    self.touchdown_start_time = None
            else:
                self.touchdown_start_time = None
        
        elif cmd_type == "completed":
            print("--- MISSION COMPLETE: UNLOCKING UI ---")
            self.current_command = None
            # We clear the queue just in case
            self.commands = []
            self.mission_finished = True

        print(cmd_type)
        return self.current_state, x, y, actual_z