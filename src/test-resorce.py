import cProfile
import pstats
import main # Assuming your main logic is in a script called your_main_script.py

profiler = cProfile.Profile()
profiler.enable()
main.main() # Call the function that starts everything
profiler.disable()

stats = pstats.Stats(profiler).sort_stats('cumtime') # Sort by cumulative time
stats.print_stats(20) # Print top 20 functions by cumulative time
# stats.dump_stats("profile_output.prof") # Save for snakeviz