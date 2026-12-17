import pickle
import pandapower as ppo
import pandapipes as ppi
from pathlib import Path
from test_simple_networks import network_fns, scale

def run_and_collect():
    ref = {}

    for fn in network_fns:
        for meshed in [True, False]:
            for feed in [True, False]:
                for sc in scale:
                    net = fn(meshed, feed, sc)

                    # Solve and collect results
                    if fn.__name__ == "six_bus_network":
                        ppo.runpp(net)
                        # collect line flows
                        line_flows = net.res_line.i_from_ka.to_dict()
                        res = {
                            "line_i_from_ka": line_flows
                        }

                    else:
                        ppi.pipeflow(net, max_iter_hyd=30)
                        # collect pipe mass flows
                        pipe_flows = net.res_pipe.mdot_from_kg_per_s.to_dict()
                        res = {
                            "pipe_mdot_from_kg_per_s": pipe_flows
                        }

                    key = (fn.__name__, meshed, feed, sc)
                    ref[key] = res

    # Determine output directory: sibling 'network_files' next to this script
    script_dir = Path(__file__).parent
    out_dir = script_dir / "network_files"
    out_dir.mkdir(exist_ok=True)

    # Write the pickle file
    with open(out_dir / "reference_data.pkl", "wb") as f:
        pickle.dump(ref, f)

if __name__ == "__main__":
    run_and_collect()