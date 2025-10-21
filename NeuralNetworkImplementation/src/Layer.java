
public class Layer {
	
	int size;
	int prevSize;
	String type; //always dense
	String activation;
	Node[] nodes;	
	public Layer(int size, int prevSize, String type, String activation) {
		this.size = size;
		this.prevSize = prevSize;
		this.type = type;
		this.activation = activation;
		nodes = new Node[size];	
	}

	
	public void initialize() {
			
		for(int i = 0; i < size; i++) {
			double[] tmpWeights = new double[prevSize];
		    for(int j = 0; j < prevSize; j++) {
		        tmpWeights[j] = (Math.random() - 0.5) * 2;
		    }
			nodes[i] = new Node(tmpWeights, 0, activation);
		    
		}
		
	}

	public double[] forwardProp(double[] x) {
		double[] res = new double[size];
		
		for(int i = 0; i < size; i++) {
			res[i] = nodes[i].calculateOutput(x);
		}
		
		return res;
		
	}
	
	public double[][] getWeights() {
	    double[][] weights = new double[size][prevSize];
	    
	    for(int i = 0; i < size; i++) {
	        weights[i] = nodes[i].weights.clone();
	    }
	    
	    return weights;
	}
	
	
	
}
