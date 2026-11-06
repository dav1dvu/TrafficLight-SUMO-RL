/**
* Name: intersectionallver2
* Based on the internal empty template. 
* Author: 33765
* Tags: 
*/

model intersectionallver2

global {
//	float speed <- 40 #km/#h;
	float step <- 0.1 #s;
	float lane_width <- 0.7#m;  
	int nb_lanes <- 6;
	
	graph road_network;
	
	point intersection_center <- {220, 220};
	float distance_to_intersection_center <- 20 #m;
	float road_length <- 100 #m;

	// Intersection entry points
	point p1 <- intersection_center + {distance_to_intersection_center, 0};   // East
	point p2 <- intersection_center - {0, distance_to_intersection_center};   // North
	point p3 <- intersection_center - {distance_to_intersection_center, 0};   // West
	point p4 <- intersection_center + {0, distance_to_intersection_center};   // South
	
	// Outer endpoints where vehicles spawn/despawn
	point p5 <- p1 + {road_length, 0};
	point p6 <- p2 - {0, road_length};
	point p7 <- p3 - {road_length, 0};
	point p8 <- p4 + {0, road_length};

	// Straight roads (Outer)
	geometry road1 <- line(p1, p5);
	geometry road2 <- line(p2, p6);
	geometry road3 <- line(p3, p7);
	geometry road4 <- line(p4, p8);
	
	// Left Turns (Inside intersection)
	float curvature <- 0.5;
	geometry road5 <- curve(p2, p1, curvature); // N to E
	geometry road6 <- curve(p3, p2, curvature); // W to N
	geometry road7 <- curve(p4, p3, curvature); // S to W
	geometry road8 <- curve(p1, p4, curvature); // E to S
	
	// Right Turns (Inside intersection)
	geometry road11 <- curve(p2, p3, -curvature); // N to W
	geometry road12 <- curve(p3, p4, -curvature); // W to S
	geometry road13 <- curve(p4, p1, -curvature); // S to E
	geometry road14 <- curve(p1, p2, -curvature); // E to N

	// Straight through (Inside intersection)
	geometry road9 <- line(p1, p3); // E to W
	geometry road10 <- line(p2, p4); // N to S
	
	list<geometry> my_roads <- [road1, road2, road3, road4, road9, road10, road5, road6, road7, road8, road11, road12, road13, road14];
	list<point> my_points <- [p1, p2, p3, p4, p5, p6, p7, p8];
	
	list<intersection> intersection_target_list;
	geometry shape <- envelope(350);
	
	// GLOBAL TRAFFIC LIGHT CONTROLLER
	int global_phase <- 0; 
	float global_counter <- 0.0;
	// Phases: 0: NS-Straight, 1: NS-Left, 2: EW-Straight, 3: EW-Left
	list<float> phase_durations <- [40#s, 25#s, 40#s, 25#s];

	init {
		loop my_point over: my_points {
			create intersection { shape <- my_point; }
		}

		intersection_target_list <- [intersection(4), intersection(5), intersection(6), intersection(7)];

		loop my_road_shape over: my_roads {
			create road {
				shape <- my_road_shape;
				num_lanes <- nb_lanes;
				maxspeed <- 60 #km/#h;
				create road {
					num_lanes <- myself.num_lanes;
					shape <- line(reverse(myself.shape.points));
					maxspeed <- myself.maxspeed;
					linked_road <- myself;
					myself.linked_road <- self;
				}
			}
		}
		
		road_network <- as_driving_graph (road, intersection);
		
		// CONFIGURE 4-WAY TRAFFIC LIGHTS VÀ PHÂN LUỒNG RẼ
		ask intersection(1) { // North (p2)
			is_traffic_signal <- true; direction_type <- 0;
			left_turn_roads <- road where (distance_to(first(each.shape.points), p2) < 1#m and distance_to(last(each.shape.points), p1) < 1#m);
			right_turn_roads <- road where (distance_to(first(each.shape.points), p2) < 1#m and distance_to(last(each.shape.points), p3) < 1#m);
			straight_roads <- road where (distance_to(first(each.shape.points), p2) < 1#m and distance_to(last(each.shape.points), p4) < 1#m);
		}
		ask intersection(3) { // South (p4)
			is_traffic_signal <- true; direction_type <- 0;
			left_turn_roads <- road where (distance_to(first(each.shape.points), p4) < 1#m and distance_to(last(each.shape.points), p3) < 1#m);
			right_turn_roads <- road where (distance_to(first(each.shape.points), p4) < 1#m and distance_to(last(each.shape.points), p1) < 1#m);
			straight_roads <- road where (distance_to(first(each.shape.points), p4) < 1#m and distance_to(last(each.shape.points), p2) < 1#m);
		}
		ask intersection(0) { // East (p1)
			is_traffic_signal <- true; direction_type <- 1;
			left_turn_roads <- road where (distance_to(first(each.shape.points), p1) < 1#m and distance_to(last(each.shape.points), p4) < 1#m);
			right_turn_roads <- road where (distance_to(first(each.shape.points), p1) < 1#m and distance_to(last(each.shape.points), p2) < 1#m);
			straight_roads <- road where (distance_to(first(each.shape.points), p1) < 1#m and distance_to(last(each.shape.points), p3) < 1#m);
		}
		ask intersection(2) { // West (p3)
			is_traffic_signal <- true; direction_type <- 1;
			left_turn_roads <- road where (distance_to(first(each.shape.points), p3) < 1#m and distance_to(last(each.shape.points), p2) < 1#m);
			right_turn_roads <- road where (distance_to(first(each.shape.points), p3) < 1#m and distance_to(last(each.shape.points), p4) < 1#m);
			straight_roads <- road where (distance_to(first(each.shape.points), p3) < 1#m and distance_to(last(each.shape.points), p1) < 1#m);
		}
	}
	
	reflex traffic_light_controller {
		global_counter <- global_counter + step;
		if (global_counter >= phase_durations[global_phase]) {
			global_counter <- 0.0;
			global_phase <- (global_phase + 1) mod 4;
		}
	}
	
	reflex init_traffic when: every(35#cycle) {
		loop start_inter over: intersection_target_list {
			create base_vehicle_species number: 1 {
				bool is_car <- flip(0.3);
				if (is_car) {
					vehicle_length <- 3.8 #m; num_lanes_occupied <- 2;
					real_speed <- (30 + rnd(10)) #km / #h; 
					max_speed <- real_speed + 10;
				} else {
					vehicle_length <- 1.9 #m; num_lanes_occupied <- 1;
					real_speed <- (40 + rnd(20)) #km / #h; 
					max_speed <- real_speed + 10;
				}
				
				location <- start_inter.location;
				
				list<intersection> possible_targets <- intersection_target_list - start_inter;
				
				intersection target_straight;
				intersection target_left;
				intersection target_right;
				
				// Xác định hướng đi dựa trên điểm xuất phát
				if (start_inter = intersection(4)) { // Xuất phát từ Đông
					target_straight <- intersection(6); // Thẳng tới Tây
					target_right <- intersection(5);    // Phải tới Bắc
					target_left <- intersection(7);     // Trái tới Nam
				} else if (start_inter = intersection(5)) { // Xuất phát từ Bắc
					target_straight <- intersection(7); // Thẳng tới Nam
					target_right <- intersection(6);    // Phải tới Tây
					target_left <- intersection(4);     // Trái tới Đông
				} else if (start_inter = intersection(6)) { // Xuất phát từ Tây
					target_straight <- intersection(4); // Thẳng tới Đông
					target_right <- intersection(7);    // Phải tới Nam
					target_left <- intersection(5);     // Trái tới Bắc
				} else if (start_inter = intersection(7)) { // Xuất phát từ Nam
					target_straight <- intersection(5); // Thẳng tới Bắc
					target_right <- intersection(4);    // Phải tới Đông
					target_left <- intersection(6);     // Trái tới Tây
				}
				
				// Gán đích đến theo xác suất chuẩn xác
				intersection chosen_target <- rnd_choice([
					target_straight :: 0.4,
					target_left :: 0.2,
					target_right :: 0.4
				]);

				do compute_path graph: road_network target: chosen_target;
				
				
				if (current_path != nil and length(current_path.edges) > 1) {
					road first_road <- road(current_path.edges[0]);
					road turn_road <- road(current_path.edges[1]);
					intersection current_node <- intersection(road_network target_of first_road);
					
					if (current_node != nil) {
						if (turn_road in current_node.left_turn_roads) {
							current_lane <- rnd(4, 5); // Làn trong cùng cho rẽ trái
							color <- #blue; 
							allowed_lanes <- [5];
						} else if (turn_road in current_node.right_turn_roads) {
							current_lane <- rnd(0, 1); // Làn ngoài cùng cho rẽ phải
							color <- #red;
//							color <- #blue; 
							allowed_lanes <- [0, 1, 2, 3];
						} else {
							current_lane <- rnd(2, 3); // Làn giữa cho đi thẳng
							color <- #green;
//							color <- #blue; 
							allowed_lanes <- [0, 1, 2, 3];
						}
					}
				} else {
					current_lane <- rnd(0, nb_lanes - 1);
					color <- #white;
				}
			}
		}
	}
} 

species intersection skills: [intersection_skill] {
	bool is_traffic_signal;
	int direction_type; 
	rgb color_straight_right <- #red;
	rgb color_left <- #red;
	list<road> left_turn_roads;
	list<road> right_turn_roads; 
	list<road> straight_roads;   

	reflex update_lights when: is_traffic_signal {
		if (direction_type = 0) { // North & South
			if (global_phase = 0) { color_straight_right <- #green; color_left <- #red; }
			else if (global_phase = 1) { color_straight_right <- #red; color_left <- #green; }
			else { color_straight_right <- #red; color_left <- #red; }
		} else { // East & West
			if (global_phase = 2) { color_straight_right <- #green; color_left <- #red; }
			else if (global_phase = 3) { color_straight_right <- #red; color_left <- #green; }
			else { color_straight_right <- #red; color_left <- #red; }
		}
	}

	aspect base {
		if is_traffic_signal {
			point dir <- {intersection_center.x - location.x, intersection_center.y - location.y};
			float angle <- atan2(dir.y, dir.x);
			point left_offset <- {cos(angle - 90) * 2.5, sin(angle - 90) * 2.5};
			point right_offset <- {cos(angle + 90) * 2.5, sin(angle + 90) * 2.5};
			
			draw circle(1) at: location + left_offset color: color_left border: #black;
			draw circle(1) at: location + right_offset color: color_straight_right border: #black;
		}
	}
}

species road skills:[road_skill] {
//	rgb color <- rgb(224, 224, 224); 
	rgb color <- #grey; 
	aspect base {
		float road_width <- num_lanes * lane_width + 0.2;
		draw (shape + road_width) color: color;
	}
}

species base_vehicle_species skills: [driving] {
	rgb color;
	graph road_graph;
	
	init {
		road_graph <- road_network;
		right_side_driving <- true;
		proba_block_node <- 0.0;
		proba_respect_priorities <- 1.0;
		proba_respect_stops <- [1.0];
		lane_change_limit <- 2;
	}
	
	point compute_position {
		if (current_road != nil) {
			float dist <- (road(current_road).num_lanes - current_lane - mean(range(num_lanes_occupied - 1)) - 0.5) * lane_width;
			if violating_oneway { dist <- -dist; }
		 	point shift_pt <- {cos(heading + 90) * dist, sin(heading + 90) * dist};
			return location + shift_pt;
		} else { return {0, 0}; }
	}
	
	reflex commute when: current_path != nil {
		bool should_stop <- false;
		if (current_road != nil and next_road != nil) {
			intersection target_inter <- intersection(road_network target_of current_road);
			if (target_inter != nil and target_inter.is_traffic_signal and distance_to(location, target_inter.location) < 3 #m) {
				
				if (next_road in target_inter.left_turn_roads) {
					if (target_inter.color_left = #red) { should_stop <- true; }
				} else if (next_road in target_inter.straight_roads or next_road in target_inter.right_turn_roads) {
					if (target_inter.color_straight_right = #red) { should_stop <- true; }
				}
				
			}
		}
		if (!should_stop) { do drive; }
	}
	
	reflex do_die when: next_road = nil and distance_to_current_target < 5 { 
		do die;
	}
	
	aspect base {
		if (current_road != nil) {
			point pos <- compute_position();
			draw rectangle(vehicle_length, lane_width * num_lanes_occupied - 0.1) at: pos color: color rotate: heading border: #black;
			draw triangle(lane_width * num_lanes_occupied - 0.1) at: pos color: #white rotate: heading + 90 border: #black;
		}
	}
}

experiment my_experiment type: gui {
	float minimum_cycle_duration  <- 0.009#s;
	output {
		display test {
			species road aspect: base;
			species base_vehicle_species aspect: base;
			species intersection aspect: base;
		}
	}
}